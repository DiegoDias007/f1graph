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


def test_hybrid_search_recalls_exact_terms_like_107_percent() -> None:
    class _UniformEmbedder:
        """Simulates a dense embedder with flat similarity so BM25 drives exact-term recall."""

        def embed_passages(self, texts: list[str]) -> np.ndarray:
            return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))

        def embed_query(self, text: str) -> np.ndarray:
            return np.array([[1.0, 0.0]], dtype=np.float32)

    store = VectorStore.build_from_docs(PROJECT_ROOT / "data" / "docs", _UniformEmbedder())

    hits = store.search("regra dos 107%", top_k=3)
    assert len(hits) == 3
    assert hits[0].doc_id == "classificacao_e_sprint.md"
    assert "107%" in hits[0].section

    compound = store.search(
        "diferença entre tempo mais rápido no Q3 e pole position com punição e regra dos 107%",
        top_k=3,
    )
    sections = [h.section for h in compound]
    assert any("Q3" in s for s in sections)
    assert any("107%" in s for s in sections)


def test_hybrid_search_falls_back_to_dense_when_no_lexical_overlap() -> None:
    class _FixedDenseEmbedder:
        def embed_passages(self, texts: list[str]) -> np.ndarray:
            vecs = np.zeros((len(texts), 2), dtype=np.float32)
            for idx in range(len(texts)):
                vecs[idx, 0] = 1.0 if idx == 1 else 0.1
                vecs[idx, 1] = 0.0 if idx == 1 else 0.99
            return vecs

        def embed_query(self, text: str) -> np.ndarray:
            return np.array([[1.0, 0.0]], dtype=np.float32)

    embedder = _FixedDenseEmbedder()
    chunks = [
        {
            "doc_id": "a.md",
            "title": "Titulo A",
            "section": "Secao A",
            "source": "FIA",
            "content": "Conteudo sobre motores.",
        },
        {
            "doc_id": "b.md",
            "title": "Titulo B",
            "section": "Secao B",
            "source": "FIA",
            "content": "Conteudo sobre aerodinamica.",
        },
    ]
    import faiss

    embeddings = embedder.embed_passages([c["content"] for c in chunks])
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    store = VectorStore(index=index, chunks=chunks, embedder=embedder)

    hits = store.search("termo_inexistente_xyz", top_k=2)
    assert [h.doc_id for h in hits] == ["b.md", "a.md"]
    assert hits[0].score == 1.0
    assert hits[0].score > hits[1].score
