import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv("../backend.env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("Error: GOOGLE_API_KEY not found.")
else:
    genai.configure(api_key=GOOGLE_API_KEY)
    print("Listing available models...")
    try:
        with open("models.txt", "w") as f:
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    f.write(m.name + "\n")
        print("Models saved to models.txt")
    except Exception as e:
        print(f"Error listing models: {e}")
