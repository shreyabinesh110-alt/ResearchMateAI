
from google import genai

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL
from rag.retriever import retrieve_relevant_chunks


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def run_summarization_agent(vector_store, question, document_id):
    """
    Summarization Agent:
    Retrieves relevant paper content and creates
    a concise, structured summary.
    """

    print("\nSummarization Agent is working...")

    # Step 1: Retrieve relevant information using RAG
    retrieved_chunks = retrieve_relevant_chunks(
    vector_store,
    question,
    document_id=document_id,
    k=5
)

    if not retrieved_chunks:
        return "No relevant information found in the document."

    # Step 2: Prepare context
    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    # Step 3: Create summarization instructions
    prompt = f"""
You are ResearchMate AI's Summarization Agent.

Your task is to summarise research paper content.

Use ONLY the retrieved document context.

Provide the summary under these headings:
1. Overview
2. Main Objectives
3. Methodology
4. Key Features or Findings
5. Conclusion

Instructions:
- Use simple and clear language.
- Keep the summary concise.
- Use bullet points where appropriate.
- Include relevant page references.
- Do not invent information.
- If a section is not covered in the context,
  mention that the available information is insufficient.

DOCUMENT CONTEXT:
{context}

USER REQUEST:
{question}

RESEARCH PAPER SUMMARY:
"""

    # Step 4: Generate summary using Gemini
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
