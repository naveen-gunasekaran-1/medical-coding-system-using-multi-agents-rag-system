# Medical Coding Service (AI-powered)

Production-ready, offline-capable FastAPI backend for predicting ICD-10-CM and ICD-10-PCS codes from clinical notes.

Quickstart

1. Create a Python 3.11 venv and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Ingest official PDFs (automatically picks the files under `data/icd-10-cm` and `data/icd-10-pcs`):

```bash
python -m medical_coding_service.app.rag.ingest --build-index
```

3. Run the server:

```bash
uvicorn medical_coding_service.app.main:app --reload
```

POST /predict with JSON `{ "clinical_note": "..." }`.

Files of interest:
- `medical_coding_service/app/main.py` - FastAPI entrypoint
- `medical_coding_service/app/models` - model wrapper and schemas
- `medical_coding_service/app/rag` - PDF ingestion and FAISS vectorstore
- `medical_coding_service/app/agents` - agent orchestrator
- `medical_coding_service/app/tools` - LangChain tool implementations
- `medical_coding_service/app/validators` - rule-based validators
