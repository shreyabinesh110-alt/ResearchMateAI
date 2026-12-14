
import time

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config.settings import GOOGLE_API_KEY


embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)


def create_vector_store(chunks, document_id):

    vector_store = Chroma(
        collection_name="research_papers_v2",
        embedding_function=embeddings,
        persist_directory="data/chroma"
    )

    batch_size = 80
    total_chunks = len(chunks)

    for start in range(0, total_chunks, batch_size):

        batch = chunks[start:start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        metadatas = [
            {
                "page": chunk["page"],
                "document_id": document_id
            }
            for chunk in batch
        ]

        ids = [
            f"{document_id}_page_{chunk['page']}_chunk_{start + i}"
            for i, chunk in enumerate(batch)
        ]

        existing_ids = set(
            vector_store.get(ids=ids)["ids"]
        )

        new_items = [
            i for i, chunk_id in enumerate(ids)
            if chunk_id not in existing_ids
        ]

        if not new_items:
            print("These chunks are already stored. Skipping...")
            continue

        new_texts = [texts[i] for i in new_items]
        new_metadatas = [metadatas[i] for i in new_items]
        new_ids = [ids[i] for i in new_items]

        print(
            f"Processing chunks {start + 1} "
            f"to {start + len(batch)}..."
        )

        vector_store.add_texts(
            texts=new_texts,
            metadatas=new_metadatas,
            ids=new_ids
        )

        print("Batch successfully stored!")

        if start + batch_size < total_chunks:
            print("Waiting 65 seconds...")
            time.sleep(65)

    print(f"Document '{document_id}' processed successfully.")

    return vector_store
