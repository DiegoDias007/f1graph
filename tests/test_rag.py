from pathlib import Path

import numpy as np

from f1graph.config import PROJECT_ROOT
from f1graph.rag.store import VectorStore, load_markdown_chunks


class _KeywordEmbedder:
    """Deterministic lightweight embedder for unit tests."""

    _vocab = ("drs", "pneus", "pontuacao", "safety", "classificacao", "punicoes", "monaco")

    def _encode(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.array([float(lower.count(term)) for term in self._vocab], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else np.ones(len(self._vocab), dtype=np.float32) / 10.0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode(text).reshape(1, -1).astype(np.float32)


def test_curated_docs_load_with_sources() -> None:
    chunks = load_markdown_chunks(PROJECT_ROOT / "data" / "docs")
    assert len(chunks) >= 20
    assert all(chunk["source"] for chunk in chunks)
    doc_ids = {chunk["doc_id"] for chunk in chunks}
    assert "drs_e_ultrapassagem.md" in doc_ids
    assert "sistema_pontuacao.md" in doc_ids


def test_vectorstore_save_load_and_search(tmp_path: Path) -> None:
    embedder = _KeywordEmbedder()
    store = VectorStore.build_from_docs(PROJECT_ROOT / "data" / "docs", embedder)
    store.save(tmp_path)

    reloaded = VectorStore.load(tmp_path, embedder)
    assert reloaded.size == store.size

    hits = reloaded.search("Como funciona o DRS?", top_k=2)
    assert len(hits) == 2
    assert hits[0].doc_id == "drs_e_ultrapassagem.md"
