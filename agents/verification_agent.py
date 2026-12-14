
from google import genai

from config.settings import GOOGLE_API_KEY, GEMINI_MODEL


# Connect to Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def run_verification_agent(document_text, generated_answer):
    """
    Verification Agent:
    Checks an AI-generated answer against
    the original research paper.
    """

    print("\nVerification Agent is working...")

    prompt = f"""
You are ResearchMate AI's Verification Agent.

Your task is to verify an AI-generated answer
using the original research paper.

Compare the generated answer with the document.

Check the following:

1. Factual Accuracy:
   Are the statements supported by the paper?

2. Unsupported Claims:
   Identify statements that cannot be confirmed.

3. Missing Information:
   Identify important information that the answer has missed.

4. Page References:
   Check whether the cited page numbers are supported
   by the provided document text.

5. Overall Assessment:
   Classify the answer as:
   - VERIFIED
   - PARTIALLY VERIFIED
   - NOT VERIFIED

Instructions:
- Use ONLY the provided document.
- Do not assume that an unsupported claim is true.
- Explain why a claim is unsupported.
- Do not invent page references.
- Use simple and clear language.

ORIGINAL RESEARCH PAPER:
{document_text}

AI-GENERATED ANSWER:
{generated_answer}

VERIFICATION REPORT:
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    return response.text
