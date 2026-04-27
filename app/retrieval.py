import json
import numpy as np
from pathlib import Path

# Lazy imports so the module can be loaded even without heavy deps installed
_model = None
_index = None
_docs = None


def _load():
    global _model, _index, _docs

    if _model is not None:
        return  # Already loaded

    from sentence_transformers import SentenceTransformer
    import faiss

    data_path = Path(__file__).parent.parent / "data" / "documents.json"
    with open(data_path) as f:
        _docs = json.load(f)

    doc_texts = [d["content"] for d in _docs]

    _model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = _model.encode(doc_texts, show_progress_bar=False)

    _index = faiss.IndexFlatL2(doc_embeddings.shape[1])
    _index.add(np.array(doc_embeddings, dtype="float32"))


def retrieve_context(query: str, k: int = 2) -> list[str]:
    """Return the top-k most relevant document snippets for *query*."""
    _load()

    query_embedding = _model.encode([query], show_progress_bar=False)
    _, indices = _index.search(np.array(query_embedding, dtype="float32"), k)
    return [_docs[i]["content"] for i in indices[0]]
