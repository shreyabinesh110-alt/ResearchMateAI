
import re


def split_text_into_chunks(text, chunk_size=1000, overlap=200):
    """Split PDF text into smaller chunks while retaining page numbers."""

    pages = re.split(r"--- Page (\d+) ---", text)

    chunks = []

    for i in range(1, len(pages), 2):
        page_number = int(pages[i])
        page_text = pages[i + 1].strip()

        start = 0

        while start < len(page_text):
            end = start + chunk_size

            chunk = page_text[start:end].strip()

            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": page_number
                })

            start += chunk_size - overlap

    return chunks
