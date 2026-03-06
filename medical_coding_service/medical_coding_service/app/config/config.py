from pydantic import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    MODEL_PATH: str = "./models/mistral-7b"  # local model folder (user supplies model)
    DATA_DIR: str = "./data"  # Root data directory for ICD files
    INDEX_DIR: str = "./data/indexes/faiss"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_TOKENS: int = 4096
    DEVICE: str = "auto"
    PDF_ROOT_CM: str = "./data/icd-10-cm"
    PDF_ROOT_PCS: str = "./data/icd-10-pcs"
    # Optional ChromaDB settings
    USE_CHROMA: bool = False
    CHROMA_PERSIST_DIR: str = "./data/indexes/chroma"
    # Which vectorstore to prefer: "faiss" or "chroma" (when both available)
    PREFERRED_VECTORSTORE: str = "faiss"
    # GROQ API settings (alternative to local model)
    USE_GROQ: bool = True  # Set to True to use GROQ API instead of local model
    GROQ_API_KEY: str = ""  # Set via environment variable GROQ_API_KEY
    GROQ_MODEL: str = "llama-3.3-70b-versatile"  # GROQ model to use

    class Config:
        env_file = ".env"


def get_settings():
    return Settings()
