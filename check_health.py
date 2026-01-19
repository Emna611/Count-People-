import requests

print("Checking health...")
try:
    response = requests.get("http://127.0.0.1:5000/health", timeout=5)
    print(f"Health Status: {response.status_code}")
    print(f"Body: {response.text}")
except Exception as e:
    print(f"Health check failed: {e}")
