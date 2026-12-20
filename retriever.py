"""Retrieve top-k relevant policy chunks from ChromaDB."""

from config import TOP_K, get_chroma_collection, get_embedding_model


def retrieve_chunks(query: str, k: int = TOP_K) -> list[dict]:
    """Return the top-k most relevant chunks and their page/source metadata."""
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    chunks: list[dict] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        chunks.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", "?"),
                "distance": round(float(dist), 4),
            }
        )
    return chunks


def format_chunks_for_prompt(chunks: list[dict]) -> str:
    """Format retrieved chunks with explicit source and page labels for both agents."""
    formatted = []
    for idx, chunk in enumerate(chunks, start=1):
        formatted.append(
            f"[Chunk {idx} | Source: {chunk['source']} | Page {chunk['page']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(formatted)
