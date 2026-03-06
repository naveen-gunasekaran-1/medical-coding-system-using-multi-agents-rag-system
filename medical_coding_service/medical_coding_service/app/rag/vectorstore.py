import faiss
import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any


class VectorStore:
    def __init__(self, index_dir: str = "./data/indexes/faiss", embedding_model: str = "all-MiniLM-L6-v2"):
        self.index_dir = Path(index_dir)
        self.embedding_model = SentenceTransformer(embedding_model)
        self.index_cm = None
        self.index_pcs = None
        self.metadata_cm = []
        self.metadata_pcs = []
        self.index = None  # For backward compatibility
        self.metadata = []
        self._load()

    def _load(self):
        # Load CM index
        cm_idx = self.index_dir / "cm" / "faiss.index"
        cm_meta = self.index_dir / "cm" / "metadata.jsonl"
        if cm_idx.exists() and cm_meta.exists():
            self.index_cm = faiss.read_index(str(cm_idx))
            self.metadata_cm = [json.loads(l) for l in cm_meta.read_text().splitlines()]
            # Set default index to CM for backward compatibility
            self.index = self.index_cm
            self.metadata = self.metadata_cm
        
        # Load PCS index
        pcs_idx = self.index_dir / "pcs" / "faiss.index"
        pcs_meta = self.index_dir / "pcs" / "metadata.jsonl"
        if pcs_idx.exists() and pcs_meta.exists():
            self.index_pcs = faiss.read_index(str(pcs_idx))
            self.metadata_pcs = [json.loads(l) for l in pcs_meta.read_text().splitlines()]

    def query(self, texts: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        if self.index is None:
            # No FAISS index available
            return [[] for _ in texts]
        
        # Filter out empty texts
        if not texts or all(not t.strip() for t in texts):
            return [[] for _ in texts]
        
        emb = self.embedding_model.encode(texts, convert_to_numpy=True)
        # Ensure emb is 2D (batch_size, embedding_dim)
        if len(emb.shape) == 1:
            emb = emb.reshape(1, -1)
        
        D, I = self.index.search(emb.astype('float32'), top_k)
        results = []
        for row in I:
            rowres = []
            for idx in row:
                if idx < 0 or idx >= len(self.metadata):
                    continue
                rowres.append(self.metadata[idx])
            results.append(rowres)
        return results
