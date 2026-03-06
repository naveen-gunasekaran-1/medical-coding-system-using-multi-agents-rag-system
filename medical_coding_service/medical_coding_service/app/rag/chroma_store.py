from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from chromadb.utils import embedding_functions
    CHROMADB_AVAILABLE = True
except Exception:
    chromadb = None
    ChromaSettings = None
    embedding_functions = None
    CHROMADB_AVAILABLE = False
from pathlib import Path


class ChromaVectorStore:
    def __init__(self, persist_dir: str = "./data/indexes/chroma", embedding_model: str = "all-MiniLM-L6-v2"):
        if not CHROMADB_AVAILABLE:
            raise RuntimeError("chromadb is not installed in the environment. Install chromadb or set USE_CHROMA=false to skip Chroma ingestion.")

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        # Use chroma client with local persistence
        self.client = chromadb.Client(ChromaSettings(chroma_db_impl="duckdb+parquet", persist_directory=str(self.persist_dir)))
        # Use SentenceTransformer through chroma helper
        self.embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self.collection = None
        self._load_or_create_collection()

    def _load_or_create_collection(self):
        name = "medical_documents"
        try:
            self.collection = self.client.get_collection(name)
        except Exception:
            self.collection = self.client.create_collection(name=name, embedding_function=self.embedding_func)

    def add_documents(self, docs: List[str], metadatas: List[Dict[str, Any]], ids: List[str] = None):
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(docs))]
        self.collection.add(ids=ids, documents=docs, metadatas=metadatas)
        self.client.persist()

    def query(self, texts: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        results = []
        for t in texts:
            res = self.collection.query(query_texts=[t], n_results=top_k)
            hits = []
            for doc, meta in zip(res.get('documents', [[]])[0], res.get('metadatas', [[]])[0]):
                hits.append({"source": meta.get('source'), "chunk": meta.get('chunk') if meta else None, "document": doc})
            results.append(hits)
        return results
