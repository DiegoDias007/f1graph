from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np

from f1graph.models import VectorChunk

_STOPWORDS = frozenset(
    {
        "a",
        "o",
        "as",
        "os",
        "e",
        "de",
        "da",
        "do",
        "das",
        "dos",
        "em",
        "na",
        "no",
        "nas",
        "nos",
        "um",
        "uma",
        "uns",
        "umas",
        "para",
        "por",
        "com",
        "sem",
        "se",
        "que",
        "como",
        "qual",
        "quais",
        "ou",
        "ao",
        "aos",
        "pela",
        "pelo",
        "pelas",
        "pelos",
        "entre",
        "sobre",
        "quando",
        "onde",
        "sao",
        "foi",
        "ser",
        "esta",
        "este",
        "essa",
        "esse",
        "isso",
        "isto",
        "num",
        "numa",
        "ate",
        "ja",
    }
)


def _tokenize_lexical(text: str) -> list[str]:
    """Normalize accents/case and tokenize while preserving numbers and percentages (e.g. 107%)."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    return [tok for tok in re.findall(r"[a-z0-9]+%?", stripped) if tok not in _STOPWORDS]


class _BM25Index:
    """Lightweight pure-Python field-weighted BM25 scorer over rule chunks."""

    def __init__(
        self,
        chunks: list[dict[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
        section_weight: int = 3,
        title_weight: int = 2,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._doc_tfs: list[dict[str, int]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()

        for chunk in chunks:
            tf: Counter[str] = Counter()
            for tok in _tokenize_lexical(chunk.get("content", "")):
                tf[tok] += 1
            for tok in _tokenize_lexical(chunk.get("title", "")):
                tf[tok] += title_weight
            for tok in _tokenize_lexical(chunk.get("section", "")):
                tf[tok] += section_weight
            self._doc_tfs.append(dict(tf))
            self._doc_lens.append(sum(tf.values()))
            for tok in tf:
                self._df[tok] += 1

        self._n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / self._n_docs) if self._n_docs else 0.0

    def score(self, query: str) -> list[float]:
        if not self._n_docs or self._avgdl == 0.0:
            return [0.0] * self._n_docs

        terms = set(_tokenize_lexical(query))
        if not terms:
            return [0.0] * self._n_docs

        scores = [0.0] * self._n_docs
        for term in terms:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
            for idx, doc_tf in enumerate(self._doc_tfs):
                tf = doc_tf.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + self._k1 * (1.0 - self._b + self._b * dl / self._avgdl)
                scores[idx] += idf * (tf * (self._k1 + 1.0)) / denom
        return scores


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
    """Persisted FAISS + BM25 hybrid (RRF) index over curated F1 rules chunks."""

    def __init__(
        self, index: faiss.Index, chunks: list[dict[str, str]], embedder: Embedder
    ) -> None:
        self._index = index
        self._chunks = chunks
        self._embedder = embedder
        self._bm25 = _BM25Index(chunks)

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
        n_chunks = len(self._chunks)
        if n_chunks == 0 or top_k <= 0:
            return []

        q_vec = self._embedder.embed_query(query)
        dense_scores, dense_indices = self._index.search(q_vec, n_chunks)

        dense_rank: dict[int, int] = {}
        dense_score_map: dict[int, float] = {}
        seen_count = 0
        current_rank = 0
        prev_score: float | None = None
        for score, raw_idx in zip(dense_scores[0], dense_indices[0], strict=True):
            idx = int(raw_idx)
            if idx < 0 or idx >= n_chunks or idx in dense_rank:
                continue
            seen_count += 1
            fscore = float(score)
            if prev_score is None or abs(prev_score - fscore) > 1e-6:
                current_rank = seen_count
                prev_score = fscore
            dense_rank[idx] = current_rank
            dense_score_map[idx] = fscore

        lex_scores = self._bm25.score(query)
        lex_candidates = [idx for idx in dense_rank if lex_scores[idx] > 0.0]
        lex_candidates.sort(key=lambda idx: (-lex_scores[idx], -dense_score_map[idx], idx))
        lexical_rank = {idx: pos for pos, idx in enumerate(lex_candidates, start=1)}

        rrf_k = 10
        max_rrf = (2.0 if lexical_rank else 1.0) / (rrf_k + 1)
        fused: list[tuple[float, float, int]] = []
        for idx, d_rank in dense_rank.items():
            rrf = 1.0 / (rrf_k + d_rank)
            l_rank = lexical_rank.get(idx)
            if l_rank is not None:
                rrf += 1.0 / (rrf_k + l_rank)
            fused.append((rrf, dense_score_map[idx], idx))

        fused.sort(key=lambda item: (-item[0], -item[1], item[2]))
        limit = min(top_k, len(fused))
        results: list[VectorChunk] = []
        for rrf, _, idx in fused[:limit]:
            chunk = self._chunks[idx]
            results.append(
                VectorChunk(
                    doc_id=chunk["doc_id"],
                    title=chunk["title"],
                    section=chunk["section"],
                    source=chunk["source"],
                    content=chunk["content"],
                    score=round(rrf / max_rrf, 4),
                )
            )
        return results
