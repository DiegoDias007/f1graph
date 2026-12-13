"""Build and persist the local FAISS vector store from curated F1 rules docs."""

from __future__ import annotations

from f1graph.config import get_settings
from f1graph.rag.store import FastEmbedder, VectorStore


def main() -> None:
    settings = get_settings()
    print(f"Loading embedding model: {settings.embedding_model}...")
    embedder = FastEmbedder(model_name=settings.embedding_model)
    store = VectorStore.build_from_docs(settings.docs_dir, embedder)
    store.save(settings.vectorstore_dir)
    print(f"Indexed {store.size} chunks into {settings.vectorstore_dir}.")

    sample = store.search("Como funciona o DRS na Formula 1?", top_k=2)
    for hit in sample:
        print(f"  [score={hit.score}] {hit.doc_id} :: {hit.section}")


if __name__ == "__main__":
    main()
