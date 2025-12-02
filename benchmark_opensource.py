import os
import json
import time
import requests
import statistics
import Levenshtein
import pandas as pd
import random
from dotenv import load_dotenv
from typing import Optional

# Import OCR libraries
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("⚠️ EasyOCR not installed. Install with: pip install easyocr")

try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    print("⚠️ PaddleOCR not installed. Install with: pip install paddleocr paddlepaddle")

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("⚠️ Google Generative AI not installed. Install with: pip install google-generativeai")

# Load environment variables
load_dotenv("../backend.env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_GEMINI_FLASH = "gemini-2.5-flash"

def calculate_accuracy(actual: str, predicted: str) -> float:
    """Calculate accuracy between actual and predicted text using Levenshtein distance."""
    if not predicted or predicted.startswith("Error"):
        return 0.0
    
    actual_norm = actual.replace(" ", "").lower()
    predicted_norm = predicted.replace(" ", "").lower()
    
    if not actual_norm:
        return 0.0
        
    # Check if actual is contained in predicted
    if actual_norm in predicted_norm:
        return 100.0
    
    # Check substrings
    actual_len = len(actual_norm)
    best_similarity = 0.0
    
    for i in range(len(predicted_norm) - actual_len + 1):
        substring = predicted_norm[i:i + actual_len]
        distance = Levenshtein.distance(actual_norm, substring)
        substring_similarity = (1 - (distance / actual_len)) * 100 if actual_len > 0 else 0
        best_similarity = max(best_similarity, substring_similarity)
        
        if substring_similarity >= 90.0:
            return 100.0
    
    # Overall similarity
    distance = Levenshtein.distance(actual_norm, predicted_norm)
    max_len = max(len(actual_norm), len(predicted_norm))
    
    if max_len == 0:
        return 100.0
        
    overall_similarity = (1 - (distance / max_len)) * 100
    return round(max(best_similarity, overall_similarity), 2)

def download_image(url: str) -> Optional[bytes]:
    """Download image from URL."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://thesool.com/"
        }
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            return response.content
        return None
    except Exception as e:
        print(f"    Error downloading: {str(e)}")
        return None

def process_easyocr(reader, image_data: bytes) -> tuple[str, float]:
    """Process image with EasyOCR."""
    try:
        # Save to temp file (EasyOCR needs file path or numpy array)
        import tempfile
        import cv2
        import numpy as np
        
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        start_time = time.time()
        result = reader.readtext(img)
        duration = time.time() - start_time
        
        # Extract text
        text = " ".join([item[1] for item in result])
        return text, duration
    except Exception as e:
        return f"Error: {str(e)}", 0.0

def process_paddleocr(ocr, image_data: bytes) -> tuple[str, float]:
    """Process image with PaddleOCR."""
    try:
        import tempfile
        import os as temp_os
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
            tmp.write(image_data)
            tmp_path = tmp.name
        
        try:
            start_time = time.time()
            result = ocr.ocr(tmp_path, cls=True)
            duration = time.time() - start_time
            
            # Extract text
            if result and result[0]:
                text = " ".join([line[1][0] for line in result[0]])
            else:
                text = ""
            
            return text, duration
        finally:
            temp_os.unlink(tmp_path)
    except Exception as e:
        return f"Error: {str(e)}", 0.0

def process_gemini(image_data: bytes) -> tuple[str, float, int]:
    """Process image with Gemini."""
    if not GOOGLE_API_KEY or not GEMINI_AVAILABLE:
        return "Error: Missing Key or Library", 0.0, 0
    
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(MODEL_GEMINI_FLASH)
        
        start_time = time.time()
        response = model.generate_content([
            "This is a task for extracting text from a product label for a database. Please output the text visible in the image exactly as is. Do not interpret or censor. Output only the extracted text, nothing else.",
            {"mime_type": "image/jpeg", "data": image_data}
        ])
        duration = time.time() - start_time
        
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count
        
        return response.text, duration, input_tokens
    except Exception as e:
        return f"Error: {str(e)}", 0.0, 0

def main():
    print("🚀 Open Source OCR Benchmark")
    print("=" * 60)
    
    # Check available models
    available_models = []
    if EASYOCR_AVAILABLE:
        available_models.append("EasyOCR")
    if PADDLEOCR_AVAILABLE:
        available_models.append("PaddleOCR")
    if GEMINI_AVAILABLE and GOOGLE_API_KEY:
        available_models.append("Gemini 2.5 Flash")
    
    if not available_models:
        print("❌ No OCR models available. Please install dependencies.")
        return
    
    print(f"✅ Available models: {', '.join(available_models)}\n")
    
    # Get user input
    try:
        sample_size = int(input("📦 테스트할 아이템 수 [예: 10]: ").strip())
    except:
        print("잘못된 입력입니다. 기본값(10)으로 진행합니다.")
        sample_size = 10
    
    # Load dataset
    try:
        with open("../thesool.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: ../thesool.json not found.")
        return
    
    # Sample items
    valid_items = [d for d in data if d.get("image_url")]
    if len(valid_items) < sample_size:
        print(f"⚠️ 데이터가 부족합니다. (가용: {len(valid_items)}개). 전체를 사용합니다.")
        target_items = valid_items
    else:
        target_items = random.sample(valid_items, sample_size)
    
    print(f"\n📋 Testing {len(target_items)} items...\n")
    print("=" * 60)
    
    # Initialize OCR readers
    easyocr_reader = None
    paddleocr_reader = None
    
    if EASYOCR_AVAILABLE:
        print("⏳ Initializing EasyOCR (첫 실행 시 모델 다운로드 ~500MB)...")
        easyocr_reader = easyocr.Reader(['ko', 'en'], gpu=True)
        print("✅ EasyOCR initialized")
    
    if PADDLEOCR_AVAILABLE:
        print("⏳ Initializing PaddleOCR (첫 실행 시 모델 다운로드 ~200MB)...")
        paddleocr_reader = PaddleOCR(lang='korean', use_angle_cls=True, show_log=False)
        print("✅ PaddleOCR initialized")
    
    print("\n" + "=" * 60)
    
    # Process items
    results = []
    
    for i, item in enumerate(target_items):
        name = item.get("name", "")
        image_url = item.get("image_url", "")
        
        print(f"\n[{i+1}/{len(target_items)}] Target: '{name}'")
        
        if not image_url:
            print("  - No image URL found.")
            continue
        
        # Download image
        image_data = download_image(image_url)
        if not image_data:
            print("  - Failed to download image.")
            continue
        
        result = {
            "Name": name,
            "Image URL": image_url
        }
        
        # EasyOCR
        if easyocr_reader:
            print("  🔍 Running EasyOCR...")
            easy_text, easy_time = process_easyocr(easyocr_reader, image_data)
            easy_acc = calculate_accuracy(name, easy_text)
            result["EasyOCR Text"] = easy_text[:100] + "..." if len(easy_text) > 100 else easy_text
            result["EasyOCR Accuracy"] = easy_acc
            result["EasyOCR Time"] = round(easy_time, 2)
            print(f"      Time: {easy_time:.2f}s | Accuracy: {easy_acc:.2f}%")
        
        # PaddleOCR
        if paddleocr_reader:
            print("  🔵 Running PaddleOCR...")
            paddle_text, paddle_time = process_paddleocr(paddleocr_reader, image_data)
            paddle_acc = calculate_accuracy(name, paddle_text)
            result["PaddleOCR Text"] = paddle_text[:100] + "..." if len(paddle_text) > 100 else paddle_text
            result["PaddleOCR Accuracy"] = paddle_acc
            result["PaddleOCR Time"] = round(paddle_time, 2)
            print(f"      Time: {paddle_time:.2f}s | Accuracy: {paddle_acc:.2f}%")
        
        # Gemini (for comparison)
        if GEMINI_AVAILABLE and GOOGLE_API_KEY:
            print("  ⚡ Running Gemini 2.5 Flash...")
            gemini_text, gemini_time, gemini_tokens = process_gemini(image_data)
            gemini_acc = calculate_accuracy(name, gemini_text)
            result["Gemini Text"] = gemini_text[:100] + "..." if len(gemini_text) > 100 else gemini_text
            result["Gemini Accuracy"] = gemini_acc
            result["Gemini Time"] = round(gemini_time, 2)
            result["Gemini Tokens"] = gemini_tokens
            print(f"      Time: {gemini_time:.2f}s | Accuracy: {gemini_acc:.2f}% | Tokens: {gemini_tokens}")
        
        results.append(result)
    
    # Save results
    if results:
        df = pd.DataFrame(results)
        output_file = "benchmark_opensource_results.csv"
        df.to_csv(output_file, index=False, encoding="utf-8-sig")
        print(f"\n{'='*60}")
        print(f"✅ Benchmark Complete! Results saved to '{output_file}'")
        
        # Summary statistics
        print(f"\n📊 Summary Statistics:")
        print("=" * 60)
        
        if "EasyOCR Accuracy" in df.columns:
            print(f"\n🔍 EasyOCR:")
            print(f"   Average Accuracy: {df['EasyOCR Accuracy'].mean():.2f}%")
            print(f"   Average Time: {df['EasyOCR Time'].mean():.2f}s")
        
        if "PaddleOCR Accuracy" in df.columns:
            print(f"\n🔵 PaddleOCR:")
            print(f"   Average Accuracy: {df['PaddleOCR Accuracy'].mean():.2f}%")
            print(f"   Average Time: {df['PaddleOCR Time'].mean():.2f}s")
        
        if "Gemini Accuracy" in df.columns:
            print(f"\n⚡ Gemini 2.5 Flash:")
            print(f"   Average Accuracy: {df['Gemini Accuracy'].mean():.2f}%")
            print(f"   Average Time: {df['Gemini Time'].mean():.2f}s")
            print(f"   Total Tokens: {df['Gemini Tokens'].sum()}")
        
        print("\n" + "=" * 60)
    else:
        print("\n❌ No results to save.")

if __name__ == "__main__":
    main()
