
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Gemini API configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Gemini model
GEMINI_MODEL = "gemini-3.5-flash-lite"

if not GOOGLE_API_KEY:
    raise ValueError("Google API key not found. Check your .env file.")
