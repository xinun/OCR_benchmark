import asyncio
import time
import os
import base64
import requests
import google.generativeai as genai
from dotenv import load_dotenv
import statistics

# Load environment variables
load_dotenv("../backend.env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
CLOVA_API_URL = os.getenv("CLOVA_OCR_API_URL")
CLOVA_SECRET_KEY = os.getenv("CLOVA_OCR_SECRET_KEY")

# Configuration
MODEL_ID = "gemini-2.5-flash"
TEST_IMAGE_URL = "https://thesool.com/common/file/view.do?atchFileId=FILE_000000000000001&fileSn=1" # Example image
CONCURRENT_USERS = 10  # Number of simultaneous requests
TOTAL_REQUESTS = 20    # Total requests to send (can be same as users for a single burst)

def download_sample_image(url):
    print(f"Downloading sample image from {url}...")
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            print("Image downloaded successfully.")
            return response.content
        else:
            print(f"Failed to download image. Status: {response.status_code}")
            return None
    except Exception as e:
        print(f"Error downloading image: {e}")
        return None

async def call_gemini_async(index, image_data):
    if not GOOGLE_API_KEY:
        return False, 0, "Missing API Key"
    
    genai.configure(api_key=GOOGLE_API_KEY)
    model = genai.GenerativeModel(MODEL_ID)
    
    start_time = time.time()
    try:
        # Run in a separate thread because the library might be synchronous blocking
        # But google-generativeai has generate_content_async
        response = await model.generate_content_async([
            "Extract text from this product label.",
            {"mime_type": "image/jpeg", "data": image_data}
        ])
        duration = time.time() - start_time
        return True, duration, None
    except Exception as e:
        duration = time.time() - start_time
        return False, duration, str(e)

async def call_clova_async(index, image_data):
    # Clova doesn't have an async SDK, so we wrap the sync call
    if not CLOVA_API_URL or not CLOVA_SECRET_KEY:
        return False, 0, "Missing Credentials"

    loop = asyncio.get_event_loop()
    
    def _request():
        request_json = {
            "images": [{
                "format": "jpg",
                "name": "stress_test",
                "data": base64.b64encode(image_data).decode("utf-8")
            }],
            "requestId": f"stress-{index}",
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
            return True, duration, None
        else:
            return False, duration, f"Status {response.status_code}"
    except Exception as e:
        duration = time.time() - start_time
        return False, duration, str(e)

async def run_stress_test(target="gemini"):
    image_data = download_sample_image(TEST_IMAGE_URL)
    if not image_data:
        return

    print(f"\n🚀 Starting Stress Test for [{target.upper()}]")
    print(f"👥 Concurrent Users: {CONCURRENT_USERS}")
    print(f"📦 Total Requests: {TOTAL_REQUESTS}")
    print("-" * 50)

    tasks = []
    for i in range(TOTAL_REQUESTS):
        if target == "gemini":
            tasks.append(call_gemini_async(i, image_data))
        else:
            tasks.append(call_clova_async(i, image_data))
    
    start_time = time.time()
    results = await asyncio.gather(*tasks)
    total_time = time.time() - start_time

    # Analyze results
    success_count = sum(1 for r in results if r[0])
    fail_count = sum(1 for r in results if not r[0])
    durations = [r[1] for r in results if r[0]]
    errors = [r[2] for r in results if not r[0]]

    print("-" * 50)
    print(f"🏁 Test Complete in {total_time:.2f}s")
    print(f"✅ Successful: {success_count}")
    print(f"❌ Failed: {fail_count}")
    
    if durations:
        print(f"⏱️ Avg Latency: {statistics.mean(durations):.2f}s")
        print(f"⚡ Max Latency: {max(durations):.2f}s")
        print(f"📉 Min Latency: {min(durations):.2f}s")
    
    if errors:
        print("\n⚠️ Common Errors:")
        error_counts = {}
        for err in errors:
            error_counts[err] = error_counts.get(err, 0) + 1
        for err, count in list(error_counts.items())[:5]:
            print(f"  - {err}: {count} times")

if __name__ == "__main__":
    print("Select Target:")
    print("1. Gemini 2.5 Flash (Recommended)")
    print("2. Clova OCR (Will likely fail with high concurrency)")
    choice = input("Enter choice (1 or 2): ").strip()
    
    target = "gemini" if choice == "1" else "clova"
    
    try:
        users = input(f"Enter number of concurrent users (default {CONCURRENT_USERS}): ").strip()
        if users.isdigit():
            CONCURRENT_USERS = int(users)
            TOTAL_REQUESTS = int(users) # For this simple test, burst size = users
    except:
        pass

    asyncio.run(run_stress_test(target))
