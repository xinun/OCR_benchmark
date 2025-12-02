import os
import json
import time
import base64
import requests
import boto3
import Levenshtein
import pandas as pd
import random
from dotenv import load_dotenv
from typing import Dict, Any, Optional

# New imports for GPT and Gemini
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    print("⚠️ 'openai' library not found. GPT models will be skipped.")

try:
    import google.generativeai as genai
except ImportError:
    genai = None
    print("⚠️ 'google-generativeai' library not found. Gemini models will be skipped.")

# Load environment variables from backend.env
load_dotenv("../backend.env")

# Configuration
CLOVA_API_URL = os.getenv("CLOVA_OCR_API_URL")
CLOVA_SECRET_KEY = os.getenv("CLOVA_OCR_SECRET_KEY")
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

AWS_REGION = "us-east-1" # Force US-East-1 for Bedrock
import os
import json
import time
import base64
import requests
import boto3
import os
import json
import time
import base64
import requests
import boto3
import Levenshtein
import pandas as pd
import random
from dotenv import load_dotenv
from typing import Dict, Any, Optional

# New imports for Gemini
try:
    import google.generativeai as genai
except ImportError:
    genai = None
    print("⚠️ 'google-generativeai' library not found. Gemini models will be skipped.")

# Load environment variables from backend.env
load_dotenv("../backend.env")

# Configuration
CLOVA_API_URL = os.getenv("CLOVA_OCR_API_URL")
CLOVA_SECRET_KEY = os.getenv("CLOVA_OCR_SECRET_KEY")
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

AWS_REGION = "us-east-1" # Force US-East-1 for Bedrock
SAMPLE_SIZE = 10 # Number of items to benchmark

# Model IDs
MODEL_GEMINI_2_5_FLASH = "gemini-2.5-flash"
MODEL_GEMINI_2_5_PRO = "gemini-2.5-pro"
MODEL_GEMINI_2_0_FLASH = "gemini-2.0-flash"

def download_image(url: str) -> Optional[bytes]:
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Referer": "https://thesool.com/"
        }
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            return response.content
        else:
            print(f"Failed to download image: {url} (Status: {response.status_code})")
            return None
    except Exception as e:
        print(f"Error downloading image: {url} ({str(e)})")
        return None

def process_clova(image_data: bytes, image_format: str = "jpg") -> tuple[str, int, int]:
    if not CLOVA_API_URL or not CLOVA_SECRET_KEY:
        return "Error: Missing Credentials", 0, 0

    try:
        request_json = {
            "images": [{
                "format": image_format,
                "name": "benchmark",
                "data": base64.b64encode(image_data).decode("utf-8")
            }],
            "requestId": "benchmark-uuid",
            "version": "V2",
            "timestamp": int(round(time.time() * 1000))
        }

        headers = {
            "X-OCR-SECRET": CLOVA_SECRET_KEY,
            "Content-Type": "application/json"
        }

        # Enforce HTTPS
        api_url = CLOVA_API_URL.replace("http://", "https://") if CLOVA_API_URL.startswith("http://") else CLOVA_API_URL
        
        response = requests.post(api_url, headers=headers, json=request_json, timeout=30)
        
        if response.status_code != 200:
            return f"Error: {response.status_code}", 0, 0

        result = response.json()
        detected_text = []
        for image in result.get("images", []):
            for field in image.get("fields", []):
                detected_text.append(field.get("inferText", ""))
        
        return " ".join(detected_text), 0, 0 # Clova doesn't provide token counts
    except Exception as e:
        return f"Error: {str(e)}", 0, 0

def process_gemini(image_data: bytes, model_id: str) -> tuple[str, int, int]:
    if not GOOGLE_API_KEY:
        return "Error: Missing Google API Key", 0, 0
    if not genai:
        return "Error: Google Generative AI library not installed", 0, 0

    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(model_id)
        
        # Gemini expects raw bytes for image parts if using inline data
        response = model.generate_content([
            "This is a task for extracting text from a product label for a database. Please output the text visible in the image exactly as is. Do not interpret or censor. Output only the extracted text, nothing else.",
            {"mime_type": "image/jpeg", "data": image_data}
        ])
        
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count
        output_tokens = usage.candidates_token_count
        
        return response.text, input_tokens, output_tokens
    except Exception as e:
        return f"Error: {str(e)}", 0, 0

def calculate_accuracy(actual: str, predicted: str) -> float:
    if not predicted or predicted.startswith("Error"):
        return 0.0
    
    # Normalize strings (remove spaces, lower case) for fairer comparison
    actual_norm = actual.replace(" ", "").lower()
    predicted_norm = predicted.replace(" ", "").lower()
    
    if not actual_norm:
        return 0.0
        
    # If the actual name is fully contained in the predicted text, give 100%
    if actual_norm in predicted_norm:
        return 100.0
    
    # Check if any substring of predicted_norm is very similar to actual_norm
    # This handles cases like "생산포소주" being close to "성산포소주"
    actual_len = len(actual_norm)
    best_similarity = 0.0
    
    # Extract all substrings of the same length as the target
    for i in range(len(predicted_norm) - actual_len + 1):
        substring = predicted_norm[i:i + actual_len]
        distance = Levenshtein.distance(actual_norm, substring)
        substring_similarity = (1 - (distance / actual_len)) * 100 if actual_len > 0 else 0
        best_similarity = max(best_similarity, substring_similarity)
        
        # If we find a very close match (90%+), consider it a perfect match
        if substring_similarity >= 90.0:
            return 100.0
    
    # If no good substring match, fall back to overall similarity
    distance = Levenshtein.distance(actual_norm, predicted_norm)
    max_len = max(len(actual_norm), len(predicted_norm))
    
    if max_len == 0:
        return 100.0
        
    overall_similarity = (1 - (distance / max_len)) * 100
    
    # Return the best of substring match or overall match
    return round(max(best_similarity, overall_similarity), 2)

def find_best_match(ocr_text: str, db_items: list) -> dict:
    """Find the best matching DB entry for the OCR text.
    Handles missing or None names gracefully.
    """
    if not ocr_text or ocr_text.startswith("Error"):
        return {"name": "No Match", "score": 0.0}

    best_match = None
    best_score = 0.0

    for item in db_items:
        db_name = item.get("name") or ""
        if not db_name:
            continue
        
        # Use the same accuracy calculation logic for consistency
        score = calculate_accuracy(db_name, ocr_text)
        
        if score > best_score:
            best_score = score
            best_match = db_name
            
        # Optimization: If perfect match found, stop early
        if best_score == 100.0:
            break

    return {"name": best_match or "No Match", "score": best_score}

def main():
    print("Starting OCR Benchmark...")
    
    try:
        with open("../thesool.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: ../thesool.json not found.")
        return

    # Randomly sample items from the dataset
    if len(data) > SAMPLE_SIZE:
        target_data = random.sample(data, SAMPLE_SIZE)
    else:
        target_data = data
    results = []

    print(f"Loaded {len(target_data)} items for benchmarking.")

    for i, item in enumerate(target_data):
        name = item.get("name", "")
        image_url = item.get("image_url", "")
        
        print(f"\n[{i+1}/{len(target_data)}] Processing: {name}")
        
        if not image_url:
            print("  - No image URL found.")
            continue

        # Download image
        image_data = download_image(image_url)
        if not image_data:
            continue

        # Determine format from URL or default to jpg
        # Handle query parameters in URL
        clean_url = image_url.split("?")[0]
        ext = clean_url.split(".")[-1].lower()
        if ext not in ["jpg", "jpeg", "png"]:
            ext = "jpg"

        # 1. Clova OCR
        print("  - Running Clova OCR...")
        start_time = time.time()
        clova_text, _, _ = process_clova(image_data, ext)
        clova_time = round(time.time() - start_time, 2)
        clova_acc = calculate_accuracy(name, clova_text)
        
        # Find best match in DB (Simulating DB lookup)
        match_result = find_best_match(clova_text, data)
        
        # 2. Gemini 2.5 Flash
        print("  - Running Gemini 2.5 Flash...")
        start_time = time.time()
        gemini_25_flash_text, gemini_25_flash_in, gemini_25_flash_out = process_gemini(image_data, MODEL_GEMINI_2_5_FLASH)
        gemini_25_flash_time = round(time.time() - start_time, 2)
        gemini_25_flash_acc = calculate_accuracy(name, gemini_25_flash_text)

        # 3. Gemini 2.5 Pro
        print("  - Running Gemini 2.5 Pro...")
        start_time = time.time()
        gemini_25_pro_text, gemini_25_pro_in, gemini_25_pro_out = process_gemini(image_data, MODEL_GEMINI_2_5_PRO)
        gemini_25_pro_time = round(time.time() - start_time, 2)
        gemini_25_pro_acc = calculate_accuracy(name, gemini_25_pro_text)

        # 4. Gemini 2.0 Flash
        print("  - Running Gemini 2.0 Flash...")
        start_time = time.time()
        gemini_20_flash_text, gemini_20_flash_in, gemini_20_flash_out = process_gemini(image_data, MODEL_GEMINI_2_0_FLASH)
        gemini_20_flash_time = round(time.time() - start_time, 2)
        gemini_20_flash_acc = calculate_accuracy(name, gemini_20_flash_text)

        print(f"\n    📊 Results:")
        print(f"    Target: '{name}'")
        print(f"\n    🔵 Clova OCR ({clova_time}s):")
        print(f"       Text: {clova_text}")
        print(f"       Accuracy: {clova_acc}%")
        print(f"       🔍 DB Match: '{match_result['name']}' (Score: {match_result['score']}%)")
        print(f"\n    ⚡ Gemini 2.5 Flash ({gemini_25_flash_time}s):")
        print(f"       Text: {gemini_25_flash_text}")
        print(f"       Accuracy: {gemini_25_flash_acc}%")
        print(f"       Tokens: In={gemini_25_flash_in}, Out={gemini_25_flash_out}")
        print(f"\n    🌟 Gemini 2.5 Pro ({gemini_25_pro_time}s):")
        print(f"       Text: {gemini_25_pro_text}")
        print(f"       Accuracy: {gemini_25_pro_acc}%")
        print(f"       Tokens: In={gemini_25_pro_in}, Out={gemini_25_pro_out}")
        print(f"\n    ✨ Gemini 2.0 Flash ({gemini_20_flash_time}s):")
        print(f"       Text: {gemini_20_flash_text}")
        print(f"       Accuracy: {gemini_20_flash_acc}%")
        print(f"       Tokens: In={gemini_20_flash_in}, Out={gemini_20_flash_out}")
        print("    " + "="*60)
        
        results.append({
            "Name": name,
            "Image URL": image_url,
            "Clova Text": clova_text[:100] + "..." if len(clova_text) > 100 else clova_text,
            "Clova Accuracy": clova_acc,
            "Clova Time": clova_time,
            "Gemini 2.5 Flash Text": gemini_25_flash_text[:100] + "..." if len(gemini_25_flash_text) > 100 else gemini_25_flash_text,
            "Gemini 2.5 Flash Accuracy": gemini_25_flash_acc,
            "Gemini 2.5 Flash Time": gemini_25_flash_time,
            "Gemini 2.5 Flash In-Tokens": gemini_25_flash_in,
            "Gemini 2.5 Pro Text": gemini_25_pro_text[:100] + "..." if len(gemini_25_pro_text) > 100 else gemini_25_pro_text,
            "Gemini 2.5 Pro Accuracy": gemini_25_pro_acc,
            "Gemini 2.5 Pro Time": gemini_25_pro_time,
            "Gemini 2.5 Pro In-Tokens": gemini_25_pro_in,
            "Gemini 2.0 Flash Text": gemini_20_flash_text[:100] + "..." if len(gemini_20_flash_text) > 100 else gemini_20_flash_text,
            "Gemini 2.0 Flash Accuracy": gemini_20_flash_acc,
            "Gemini 2.0 Flash Time": gemini_20_flash_time,
            "Gemini 2.0 Flash In-Tokens": gemini_20_flash_in
        })

        # Optional: Sleep to avoid rate limits if necessary
        # time.sleep(0.5)

    # Save results
    df = pd.DataFrame(results)
    df.to_csv("benchmark_results.csv", index=False, encoding="utf-8-sig")
    print("\nBenchmark Complete! Results saved to 'benchmark_results.csv'")
    
    if not df.empty:
        print("\nAverage Accuracy:")
        print(f"Clova: {df['Clova Accuracy'].mean():.2f}%")
        print(f"Gemini 2.5 Flash: {df['Gemini 2.5 Flash Accuracy'].mean():.2f}%")
        print(f"Gemini 2.5 Pro: {df['Gemini 2.5 Pro Accuracy'].mean():.2f}%")
        print(f"Gemini 2.0 Flash: {df['Gemini 2.0 Flash Accuracy'].mean():.2f}%")
        
        print("\nAverage Time (seconds):")
        print(f"Clova: {df['Clova Time'].mean():.2f}s")
        print(f"Gemini 2.5 Flash: {df['Gemini 2.5 Flash Time'].mean():.2f}s")
        print(f"Gemini 2.5 Pro: {df['Gemini 2.5 Pro Time'].mean():.2f}s")
        print(f"Gemini 2.0 Flash: {df['Gemini 2.0 Flash Time'].mean():.2f}s")
        
        print("\nAverage Input Tokens:")
        print(f"Gemini 2.5 Flash: {df['Gemini 2.5 Flash In-Tokens'].mean():.1f}")
        print(f"Gemini 2.5 Pro: {df['Gemini 2.5 Pro In-Tokens'].mean():.1f}")
        print(f"Gemini 2.0 Flash: {df['Gemini 2.0 Flash In-Tokens'].mean():.1f}")

if __name__ == "__main__":
    main()
