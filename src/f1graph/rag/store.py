from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from f1graph.models import VectorChunk


class Embedder(Protocol):
    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """Local ONNX multilingual embedder via fastembed."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self._use_e5_prefix = "e5" in model_name.lower()

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (vectors / norms).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        prepared = [f"passage: {t}" for t in texts] if self._use_e5_prefix else texts
        matrix = np.vstack(list(self._model.embed(prepared))).astype(np.float32)
        return self._normalize(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        prepared = f"query: {text}" if self._use_e5_prefix else text
        vec = np.vstack(list(self._model.embed([prepared]))).astype(np.float32)
        return self._normalize(vec)


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, flags=re.DOTALL)
    if not match:
        return {}, raw_text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip()] = val.strip()
    return meta, match.group(2)


def load_markdown_chunks(docs_dir: Path) -> list[dict[str, str]]:
    """Split each curated Markdown file into section-level chunks with source metadata."""
    chunks: list[dict[str, str]] = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        title = meta.get("title", path.stem.replace("_", " ").title())
        source = meta.get("source", "Curadoria propria")

        sections = re.split(r"(?m)^##\s+", body.strip())
        for part in sections:
            part = part.strip()
            if not part:
                continue
            lines = part.splitlines()
            section = lines[0].strip()
            content = "\n".join(lines[1:]).strip()
            if not content:
                continue
            chunks.append(
                {
                    "doc_id": path.name,
                    "title": title,
                    "section": section,
                    "source": source,
                    "content": content,
                }
            )
    return chunks


class VectorStore:
    """Persisted FAISS cosine-similarity index over curated F1 rules chunks."""

    def __init__(
        self, index: faiss.Index, chunks: list[dict[str, str]], embedder: Embedder
    ) -> None:
        self._index = index
        self._chunks = chunks
        self._embedder = embedder

    @property
    def embedding_model(self) -> str:
        return getattr(self._embedder, "model_name", type(self._embedder).__name__)

    @property
    def size(self) -> int:
        return len(self._chunks)

    @classmethod
    def build_from_docs(cls, docs_dir: Path, embedder: Embedder) -> VectorStore:
        chunks = load_markdown_chunks(docs_dir)
        if not chunks:
            raise ValueError(f"No Markdown chunks found in {docs_dir}.")

        texts = [f"{c['title']} - {c['section']}\n{c['content']}" for c in chunks]
        embeddings = embedder.embed_passages(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return cls(index=index, chunks=chunks, embedder=embedder)

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(output_dir / "index.faiss"))
        (output_dir / "chunks.json").write_text(
            json.dumps(self._chunks, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, store_dir: Path, embedder: Embedder) -> VectorStore:
        index_path = store_dir / "index.faiss"
        chunks_path = store_dir / "chunks.json"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"Vector store not found in {store_dir}. Run scripts/build_vectorstore.py first."
            )
        index = faiss.read_index(str(index_path))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return cls(index=index, chunks=chunks, embedder=embedder)

    def search(self, query: str, top_k: int = 3) -> list[VectorChunk]:
        q_vec = self._embedder.embed_query(query)
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(q_vec, k)
        results: list[VectorChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            chunk = self._chunks[int(idx)]
            results.append(
                VectorChunk(
                    doc_id=chunk["doc_id"],
                    title=chunk["title"],
                    section=chunk["section"],
                    source=chunk["source"],
                    content=chunk["content"],
                    score=round(float(score), 4),
                )
            )
        return results
