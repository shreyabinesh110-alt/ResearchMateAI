
from google import genai

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL
from rag.retriever import retrieve_relevant_chunks


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def run_research_analyst(vector_store, question, document_id):
    """
    Research Analyst Agent:
    Retrieves relevant research-paper content
    and generates a structured analysis.
    """

    print("\nResearch Analyst Agent is working...")

    # Step 1: Retrieve relevant information using RAG
    retrieved_chunks = retrieve_relevant_chunks(
    vector_store,
    question,
    document_id=document_id,
    k=5
)

    if not retrieved_chunks:
        return "No relevant information found in the document."

    # Step 2: Prepare the retrieved context
    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nPage {chunk['page']}:\n"
            f"{chunk['text']}\n"
        )

    # Step 3: Prepare the agent's instructions
    prompt = f"""
You are ResearchMate AI's Research Analyst Agent.

Your responsibility is to analyse research papers
and provide clear, structured answers.

Use ONLY the retrieved document context.

Instructions:
1. Identify the important information.
2. Explain the key ideas in simple language.
3. Organise the analysis using headings and bullet points.
4. Include relevant page references.
5. Do not invent facts or unsupported conclusions.
6. If information is missing, clearly mention it.

RETRIEVED DOCUMENT CONTEXT:
{context}

RESEARCH QUESTION:
{question}

STRUCTURED RESEARCH ANALYSIS:
"""

    # Step 4: Generate the research analysis
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
