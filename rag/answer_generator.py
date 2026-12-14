
from google import genai
from config.settings import GOOGLE_API_KEY, GEMINI_MODEL


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def generate_answer(question, retrieved_chunks):
    """Generate an answer using information retrieved from PDFs."""

    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
You are ResearchMate AI, a research paper analysis assistant.

Answer the user's question using ONLY the provided document context.

Instructions:
1. Give a clear and simple answer.
2. Do not invent information.
3. Include page number references in your answer.
4. If the answer is not available in the context,
   clearly say that the document does not provide enough information.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

YOUR ANSWER:
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
