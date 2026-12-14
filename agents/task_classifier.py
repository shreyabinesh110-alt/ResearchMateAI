
from google import genai

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def classify_research_task(question):
    """
    Task Classification Agent:
    Understands the user's request and selects
    the appropriate specialised research agent.
    """

    prompt = f"""
You are ResearchMate AI's Task Classification Agent.

Your job is to understand the user's request
and select the correct agent.

Available agents:

1. analysis
   For questions about research paper content,
   objectives, methodology, features or findings.

2. summary
   For requests to summarise a research paper.

3. comparison
   For requests to compare two or more research papers.

4. verification
   For requests to verify facts, claims or AI-generated answers.

USER REQUEST:
{question}

Return ONLY one of these words:
analysis
summary
comparison
verification
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    task = response.text.strip().lower()

    if task not in [
        "analysis",
        "summary",
        "comparison",
        "verification"
    ]:
        return "analysis"

    return task
