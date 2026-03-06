from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
from pydantic import BaseModel
from typing import List, Dict, Any

from .config.config import Settings
from .logging.logging_setup import setup_logging
from .models.schemas import (
    PredictRequest, PredictResponse,
    CodeLookupRequest, CodeLookupResponse,
    CodeBatchLookupRequest, CodeBatchLookupResponse,
    CodeSearchRequest, CodeSearchResponse
)
from .models.model_wrapper import HFModel
from .models.llm_wrapper import GroqLLM
from .agents.agent import CodingAgent
from .rag.vectorstore import VectorStore
from .rag.chroma_store import ChromaVectorStore
from .middleware.rate_limiter import RateLimitMiddleware
from .tools.code_lookup import CodeLookupTool
from .config.config import Settings
from redis import asyncio as aioredis

settings = Settings()
logger = setup_logging()

app = FastAPI(title="Medical Coding Service")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
# rate limiting middleware
app.add_middleware(RateLimitMiddleware, calls=120, period=60)

# Optional Redis caching (placeholder)
_redis = None
if settings.__dict__.get('USE_REDIS', False):
    try:
        _redis = aioredis.from_url(settings.__dict__.get('REDIS_URL', 'redis://localhost:6379/0'))
    except Exception:
        _redis = None

# Global singletons (simple for this scaffold)
_model = None
_vectorstore = None
_agent = None
_llm = None  # Track LLM (GROQ or local model wrapper)
_code_lookup = None  # Code lookup tool


def init_components():
    global _model, _vectorstore, _agent, _llm, _code_lookup
    import os
    
    # Initialize Code Lookup Tool with absolute path
    if _code_lookup is None:
        try:
            # Use absolute path for data directory
            data_dir = getattr(settings, 'DATA_DIR', './data')
            if not os.path.isabs(data_dir):
                # Start from this file's location and go up to project root
                # This file is at: medical_coding_service/app/main.py
                # We need to get to: project_root/data
                current_file = os.path.abspath(__file__)  # /Users/.../medical_coding_service/app/main.py
                # Go up 4 levels: app -> medical_coding_service -> medical_coding_service -> project_root
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
                data_dir = os.path.join(project_root, 'data')
            data_dir = os.path.abspath(data_dir)
            _code_lookup = CodeLookupTool(data_dir=data_dir)
            logger.info(f"Code lookup tool initialized with data_dir: {data_dir}")
        except Exception as e:
            logger.warning(f"Failed to initialize code lookup tool: {e}")
            import traceback
            logger.warning(traceback.format_exc())
            _code_lookup = None
    
    # Initialize LLM (GROQ or local model)
    llm = None
    use_groq = str(settings.USE_GROQ).lower() in ('true', '1', 'yes')
    logger.info(f"USE_GROQ={settings.USE_GROQ}, parsed as {use_groq}, API_KEY exists={bool(settings.GROQ_API_KEY)}")
    
    if use_groq and settings.GROQ_API_KEY:
        try:
            llm = GroqLLM(api_key=settings.GROQ_API_KEY, model=settings.GROQ_MODEL, temperature=0.0, max_tokens=512)
            _llm = llm
            logger.info(f"Using GROQ API with model {settings.GROQ_MODEL}")
        except Exception as e:
            logger.warning(f"Failed to initialize GROQ: {e}")
            import traceback
            logger.warning(traceback.format_exc())
    
    if llm is None and _model is None:
        # Only load local model if GROQ not available and path exists
        if os.path.exists(settings.MODEL_PATH):
            try:
                _model = HFModel(model_name_or_path=settings.MODEL_PATH)
                logger.info(f"Model loaded from {settings.MODEL_PATH}")
            except Exception as e:
                logger.warning(f"Failed to load model: {e}. Running without model.")
                _model = None
        else:
            logger.warning(f"Model path {settings.MODEL_PATH} does not exist. Running without model.")
            _model = None
    
    if _vectorstore is None:
        # Prefer vectorstore based on settings. If FAISS index missing and USE_CHROMA, use Chroma.
        if settings.PREFERRED_VECTORSTORE == "chroma" or settings.USE_CHROMA:
            try:
                _vectorstore = ChromaVectorStore(persist_dir=settings.CHROMA_PERSIST_DIR, embedding_model=settings.EMBEDDING_MODEL)
            except Exception:
                # fallback to FAISS
                _vectorstore = VectorStore(index_dir=settings.INDEX_DIR)
        else:
            _vectorstore = VectorStore(index_dir=settings.INDEX_DIR)
            # If FAISS index not loaded and chroma enabled, try chroma
            if (_vectorstore.index is None) and settings.USE_CHROMA:
                _vectorstore = ChromaVectorStore(persist_dir=settings.CHROMA_PERSIST_DIR, embedding_model=settings.EMBEDDING_MODEL)
    
    if _agent is None:
        _agent = CodingAgent(model=_model, vectorstore=_vectorstore, llm=llm)


@app.on_event("startup")
async def startup_event():
    init_components()
    logger.info("Service started, components initialized")


@app.get("/health")
async def health():
    init_components()
    status = {
        "model_loaded": _model is not None or _llm is not None,
        "vectorstore_loaded": _vectorstore is not None and getattr(_vectorstore, 'index', True) is not None,
        "llm_type": "groq" if _llm is not None and not _model else "local" if _model else "none"
    }
    return status


@app.post("/reindex")
async def reindex(background_tasks: BackgroundTasks):
    # Trigger a background reindex using the ingest module
    init_components()
    try:
        from .rag.ingest import build_faiss_index, ingest_into_chroma
        s = Settings()
        # run in background to avoid blocking API
        background_tasks.add_task(build_faiss_index, s.PDF_ROOT_CM, s.INDEX_DIR + "/cm", s.EMBEDDING_MODEL)
        background_tasks.add_task(build_faiss_index, s.PDF_ROOT_PCS, s.INDEX_DIR + "/pcs", s.EMBEDDING_MODEL)
        if s.USE_CHROMA:
            background_tasks.add_task(ingest_into_chroma, s.PDF_ROOT_CM, s.CHROMA_PERSIST_DIR + "/cm", s.EMBEDDING_MODEL)
            background_tasks.add_task(ingest_into_chroma, s.PDF_ROOT_PCS, s.CHROMA_PERSIST_DIR + "/pcs", s.EMBEDDING_MODEL)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reindex failed to start: {e}")

    return {"status": "reindex started"}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, background_tasks: BackgroundTasks):
    init_components()
    start = time.time()
    # Input sanitization & token limit enforcement
    note = req.clinical_note.strip()
    if not note:
        raise HTTPException(status_code=400, detail="Empty clinical note")

    try:
        result = await _agent.run(note)
    except Exception as e:
        logger.error("Agent execution failed: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal inference error: {str(e)}")

    execution_time = time.time() - start
    response = PredictResponse(
        diagnosis_codes=result.get("diagnosis_codes", []),
        procedure_codes=result.get("procedure_codes", []),
        reasoning_trace=result.get("reasoning_trace", []),
        confidence_score=result.get("confidence_score", 0.0),
        execution_time=execution_time,
        token_usage=result.get("token_usage", {}),
    )

    logger.info("Prediction complete", extra={"execution_time": execution_time, "confidence": response.confidence_score})
    return response


@app.post("/lookup_code", response_model=CodeLookupResponse)
async def lookup_code(req: CodeLookupRequest):
    """
    Lookup a single ICD code and get its clinical description
    
    Example:
    POST /lookup_code
    {"code": "E11.21"}
    
    Returns:
    {
        "code": "E11.21",
        "type": "ICD-10-CM",
        "description": "Type 2 diabetes mellitus with diabetic nephropathy"
    }
    """
    init_components()
    
    if not req.code or not req.code.strip():
        raise HTTPException(status_code=400, detail="Code cannot be empty")
    
    if _code_lookup is None:
        raise HTTPException(status_code=500, detail="Code lookup tool not initialized")
    
    result = _code_lookup.lookup(req.code)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Code '{req.code}' not found in ICD database")
    
    return CodeLookupResponse(**result)


@app.post("/lookup_codes", response_model=CodeBatchLookupResponse)
async def lookup_codes(req: CodeBatchLookupRequest):
    """
    Lookup multiple ICD codes
    
    Example:
    POST /lookup_codes
    {"codes": ["E11.21", "N18.6", "Z99.2"]}
    
    Returns:
    {
        "results": [
            {"code": "E11.21", "type": "ICD-10-CM", "description": "..."},
            {"code": "N18.6", "type": "ICD-10-CM", "description": "..."},
            ...
        ]
    }
    """
    init_components()
    
    if not req.codes:
        raise HTTPException(status_code=400, detail="Codes list cannot be empty")
    
    if _code_lookup is None:
        raise HTTPException(status_code=500, detail="Code lookup tool not initialized")
    
    results = _code_lookup.lookup_batch(req.codes)
    return CodeBatchLookupResponse(results=results)


@app.post("/search_codes", response_model=CodeSearchResponse)
async def search_codes(req: CodeSearchRequest):
    """
    Search for ICD codes by keyword in description
    
    Example:
    POST /search_codes
    {
        "query": "diabetes nephropathy",
        "code_type": "cm",
        "limit": 5
    }
    
    Returns:
    {
        "query": "diabetes nephropathy",
        "results": [
            {"code": "E11.21", "type": "ICD-10-CM", "description": "..."},
            ...
        ],
        "total": 1
    }
    """
    init_components()
    
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    if _code_lookup is None:
        raise HTTPException(status_code=500, detail="Code lookup tool not initialized")
    
    results = _code_lookup.search_by_description(
        query=req.query,
        code_type=req.code_type or "all",
        limit=req.limit or 10
    )
    
    return CodeSearchResponse(query=req.query, results=results, total=len(results))

