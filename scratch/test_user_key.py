import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "")

print(f"Key loaded: {api_key[:6]}...{api_key[-4:]} (Length: {len(api_key)})")

# Test 1: with ?key=
url1 = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
try:
    res = requests.post(
        url1,
        headers={"Content-Type": "application/json"},
        json={"contents": [{"parts": [{"text": "Say OK"}]}]},
        timeout=10,
    )
    print("Test 1 (key in query) status:", res.status_code)
    print("Response 1:", res.text[:200])
except Exception as e:
    print("Test 1 failed:", type(e), e)

# Test 2: with x-goog-api-key
url2 = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
try:
    res = requests.post(
        url2,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json={"contents": [{"parts": [{"text": "Say OK"}]}]},
        timeout=10,
    )
    print("Test 2 (x-goog-api-key) status:", res.status_code)
    print("Response 2:", res.text[:200])
except Exception as e:
    print("Test 2 failed:", type(e), e)
