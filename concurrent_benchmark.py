import asyncio
import time
import os
import json
import base64
import requests
import random
import statistics
import Levenshtein
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv("../backend.env")

CLOVA_API_URL = os.getenv("CLOVA_OCR_API_URL")
CLOVA_SECRET_KEY = os.getenv("CLOVA_OCR_SECRET_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

MODEL_GEMINI_FLASH = "gemini-2.5-flash"

def calculate_accuracy(actual: str, predicted: str) -> float:
    if not predicted or predicted.startswith("Error"):
        return 0.0
    
    actual_norm = actual.replace(" ", "").lower()
    predicted_norm = predicted.replace(" ", "").lower()
    
    if not actual_norm:
        return 0.0
        
    if actual_norm in predicted_norm:
        return 100.0
    
    actual_len = len(actual_norm)
    best_similarity = 0.0
    
    for i in range(len(predicted_norm) - actual_len + 1):
        substring = predicted_norm[i:i + actual_len]
        distance = Levenshtein.distance(actual_norm, substring)
        substring_similarity = (1 - (distance / actual_len)) * 100 if actual_len > 0 else 0
        best_similarity = max(best_similarity, substring_similarity)
        
        if substring_similarity >= 90.0:
            return 100.0
    
    distance = Levenshtein.distance(actual_norm, predicted_norm)
    max_len = max(len(actual_norm), len(predicted_norm))
    
    if max_len == 0:
        return 100.0
        
    overall_similarity = (1 - (distance / max_len)) * 100
    return round(max(best_similarity, overall_similarity), 2)

def download_image(url: str) -> bytes:
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Referer": "https://thesool.com/"
        }
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            return response.content
        return None
    except:
        return None

async def process_gemini_async(semaphore, index, item):
    name = item.get("name", "")
    image_url = item.get("image_url", "")
    
    async with semaphore:
        # Simulate user workflow: Download -> OCR
        image_data = await asyncio.to_thread(download_image, image_url)
        if not image_data:
             return {"success": False, "error": "Download Failed", "time": 0, "accuracy": 0, "tokens": 0, "name": name}

        if not GOOGLE_API_KEY:
            return {"success": False, "error": "Missing Key", "time": 0, "accuracy": 0, "tokens": 0, "name": name}

        genai.configure(api_key=GOOGLE_API_KEY)
        model = genai.GenerativeModel(MODEL_GEMINI_FLASH)
        
        start_time = time.time()
        try:
            response = await model.generate_content_async([
                "This is a task for extracting text from a product label for a database. Please output the text visible in the image exactly as is. Do not interpret or censor. Output only the extracted text, nothing else.",
                {"mime_type": "image/jpeg", "data": image_data}
            ])
            duration = time.time() - start_time
            
            usage = response.usage_metadata
            input_tokens = usage.prompt_token_count
            
            acc = calculate_accuracy(name, response.text)
            
            return {
                "success": True,
                "text": response.text,
                "time": duration,
                "tokens": input_tokens,
                "accuracy": acc,
                "name": name
            }
        except Exception as e:
            duration = time.time() - start_time
            return {"success": False, "error": str(e), "time": duration, "accuracy": 0, "tokens": 0, "name": name}

async def process_clova_async(semaphore, index, item):
    name = item.get("name", "")
    image_url = item.get("image_url", "")

    async with semaphore:
        image_data = await asyncio.to_thread(download_image, image_url)
        if not image_data:
             return {"success": False, "error": "Download Failed", "time": 0, "accuracy": 0, "tokens": 0, "name": name}

        if not CLOVA_API_URL or not CLOVA_SECRET_KEY:
            return {"success": False, "error": "Missing Key", "time": 0, "accuracy": 0, "name": name}

        loop = asyncio.get_event_loop()
        
        def _request():
            request_json = {
                "images": [{
                    "format": "jpg",
                    "name": "benchmark",
                    "data": base64.b64encode(image_data).decode("utf-8")
                }],
                "requestId": f"bench-{index}",
                "version": "V2",
                "timestamp": int(round(time.time() * 1000))
            }
            headers = {
                "X-OCR-SECRET": CLOVA_SECRET_KEY,
                "Content-Type": "application/json"
            }
            api_url = CLOVA_API_URL.replace("http://", "https://") if CLOVA_API_URL.startswith("http://") else CLOVA_API_URL
            return requests.post(api_url, headers=headers, json=request_json, timeout=30)

        start_time = time.time()
        try:
            response = await loop.run_in_executor(None, _request)
            duration = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                detected_text = []
                for image in result.get("images", []):
                    for field in image.get("fields", []):
                        detected_text.append(field.get("inferText", ""))
                
                text = " ".join(detected_text)
                acc = calculate_accuracy(name, text)
                
                return {
                    "success": True,
                    "text": text,
                    "time": duration,
                    "tokens": 0,
                    "accuracy": acc,
                    "name": name
                }
            else:
                return {"success": False, "error": f"Status {response.status_code}", "time": duration, "accuracy": 0, "tokens": 0, "name": name}
        except Exception as e:
            duration = time.time() - start_time
            return {"success": False, "error": str(e), "time": duration, "accuracy": 0, "tokens": 0, "name": name}

async def run_concurrent_benchmark():
    print("🚀 Concurrent Benchmark: Clova vs Gemini 2.5 Flash")
    
    try:
        users = int(input("👥 동시 접속자 수 (Concurrent Users) [예: 10]: ").strip())
        sample_size = int(input("📦 DB에서 선택할 아이템 수 (Total Items) [예: 20]: ").strip())
    except:
        print("잘못된 입력입니다. 기본값(Users=5, Items=10)으로 진행합니다.")
        users = 5
        sample_size = 10

    # Load Dataset
    try:
        with open("../thesool.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except:
        print("Error: ../thesool.json not found.")
        return

    # Sample Items
    valid_items = [d for d in data if d.get("image_url")]
    if len(valid_items) < sample_size:
        print(f"⚠️ 데이터가 부족합니다. (가용: {len(valid_items)}개). 전체를 사용합니다.")
        target_items = valid_items
    else:
        target_items = random.sample(valid_items, sample_size)
    
    print(f"\n📋 테스트 설정: 동시접속 {users}명 / 총 {len(target_items)}개 아이템 처리")
    print("-" * 60)
    
    semaphore = asyncio.Semaphore(users)
    
    # 1. Gemini
    print(f"\n⚡ Gemini 2.5 Flash 테스트 시작...")
    tasks = [process_gemini_async(semaphore, i, item) for i, item in enumerate(target_items)]
    gemini_results = await asyncio.gather(*tasks)
    
    # 2. Clova
    print(f"\n🔵 Clova OCR 테스트 시작...")
    tasks = [process_clova_async(semaphore, i, item) for i, item in enumerate(target_items)]
    clova_results = await asyncio.gather(*tasks)
    
    # Analyze
    def analyze(results, model_name):
        successes = [r for r in results if r["success"]]
        failures = [r for r in results if not r["success"]]
        
        avg_time = statistics.mean([r["time"] for r in successes]) if successes else 0
        avg_tokens = statistics.mean([r["tokens"] for r in successes]) if successes else 0
        total_tokens = sum([r["tokens"] for r in successes]) if successes else 0
        avg_acc = statistics.mean([r["accuracy"] for r in successes]) if successes else 0
        
        print(f"\n📊 {model_name} Results:")
        print(f"  ✅ Success Rate: {len(successes)}/{len(results)} ({len(successes)/len(results)*100:.1f}%)")
        print(f"  ⏱️ Avg Time: {avg_time:.2f}s")
        print(f"  🎯 Avg Accuracy: {avg_acc:.2f}%")
        if avg_tokens > 0:
            print(f"  🪙 Tokens: Avg={avg_tokens:.1f} | Total={total_tokens}")
        
        # Show detailed results for each item
        print(f"\n  📋 Detailed Results:")
        for i, r in enumerate(results, 1):
            print(f"\n    [{i}] Target: '{r['name']}'")
            if r["success"]:
                ocr_text = r.get("text", "")
                # Truncate long text
                display_text = ocr_text if len(ocr_text) <= 60 else ocr_text[:60] + "..."
                print(f"        OCR Result: {display_text}")
                print(f"        Accuracy: {r['accuracy']:.2f}% | Time: {r['time']:.2f}s")
                if r.get("tokens", 0) > 0:
                    print(f"        Tokens: {r['tokens']}")
            else:
                print(f"        ❌ Error: {r.get('error', 'Unknown')}")
        
        if failures:
            print(f"\n  ⚠️ Summary - Failures: {len(failures)}")
            error_counts = {}
            for r in failures:
                err = r['error']
                error_counts[err] = error_counts.get(err, 0) + 1
            for err, count in list(error_counts.items())[:3]:
                print(f"     - {err}: {count}건")

    analyze(gemini_results, "Gemini 2.5 Flash")
    analyze(clova_results, "Clova OCR")

if __name__ == "__main__":
    asyncio.run(run_concurrent_benchmark())
