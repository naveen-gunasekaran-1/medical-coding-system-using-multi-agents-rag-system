from pathlib import Path
import json
from sentence_transformers import SentenceTransformer
import faiss


def load_faiss(index_path: str):
    idx = faiss.read_index(index_path)
    return idx


def load_metadata(meta_path: str):
    metas = []
    with open(meta_path, 'r') as f:
        for line in f:
            metas.append(json.loads(line))
    return metas


def embed_query(model_name: str, text: str):
    embedder = SentenceTransformer(model_name)
    emb = embedder.encode([text], convert_to_numpy=True)
    return emb


def query(index_path: str, meta_path: str, query_text: str, model_name: str = 'all-MiniLM-L6-v2', top_k: int = 5):
    idx = load_faiss(index_path)
    metas = load_metadata(meta_path)
    q = embed_query(model_name, query_text)
    D, I = idx.search(q, top_k)
    results = []
    for dist, iid in zip(D[0], I[0]):
        m = metas[iid]
        results.append({'distance': float(dist), 'source': m.get('source'), 'chunk': m.get('chunk')})
    return results


if __name__ == '__main__':
    cm_idx = Path('data/indexes/faiss/cm/faiss.index')
    cm_meta = Path('data/indexes/faiss/cm/metadata.jsonl')
    if not cm_idx.exists():
        print('FAISS index not found at', cm_idx)
        raise SystemExit(1)

    res = query(str(cm_idx), str(cm_meta), 'acute myocardial infarction', top_k=5)
    for r in res:
        print(r)
