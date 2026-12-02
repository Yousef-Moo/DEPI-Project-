
import os
from dotenv import load_dotenv
from google import genai

# Read API key from .env
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found in .env")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Send a test question
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain RAG in two simple sentences."
)

print("Gemini connection successful!")
print(response.text)
