
def retrieve_relevant_chunks(vector_store, question, document_id, k=3):
    """Retrieve relevant chunks from a specific research paper."""

    results = vector_store.similarity_search(
        question,
        k=k,
        filter={"document_id": document_id}
    )

    retrieved_chunks = []

    for result in results:
        retrieved_chunks.append({
            "text": result.page_content,
            "page": result.metadata.get("page", "Unknown"),
            "document_id": result.metadata.get("document_id", "Unknown")
        })

    return retrieved_chunks
