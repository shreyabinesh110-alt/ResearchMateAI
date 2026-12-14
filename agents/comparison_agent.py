
from google import genai

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def run_comparison_agent(paper1_text, paper2_text):
    """
    Comparison Agent:
    Compares two research papers based on
    their objectives, methodologies, findings and limitations.
    """

    print("\nComparison Agent is working...")

    # Prepare the comparison instructions
    prompt = f"""
You are ResearchMate AI's Comparison Agent.

Your task is to compare two research papers.

Analyse ONLY the information provided below.

Compare the papers using these categories:

1. Research Objectives
2. Methodologies
3. Technologies Used
4. Key Findings
5. Limitations
6. Similarities
7. Major Differences

Instructions:
- Explain the comparison in simple language.
- Use headings and bullet points.
- Use a comparison table where appropriate.
- Do not invent information.
- If information is missing, mention it clearly.
- Keep the comparison organised and meaningful.

PAPER 1:
{paper1_text}

PAPER 2:
{paper2_text}

COMPARATIVE ANALYSIS:
"""

    # Generate comparison using Gemini
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
