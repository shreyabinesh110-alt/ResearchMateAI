
from pypdf import PdfReader


def load_pdf(file_path):
    """Extract text from a research paper PDF."""

    reader = PdfReader(file_path)

    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:
            extracted_text += (
                f"\n\n--- Page {page_number} ---\n"
            )
            extracted_text += page_text

    return extracted_text


if __name__ == "__main__":
    print("PDF Document Loader is ready!")
