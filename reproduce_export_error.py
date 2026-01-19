import requests

print("Attempting to export count data...")
try:
    response = requests.post("http://127.0.0.1:5000/api/analytics/count/export?hours=24", timeout=60)
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {response.text}")
except Exception as e:
    print(f"Request failed: {e}")
