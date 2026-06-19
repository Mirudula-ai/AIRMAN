import requests

try:
    print("Health:", requests.get("http://localhost:8000/health").json())
    
    # Try ask
    print("Ask:", requests.post("http://localhost:8000/ask", json={
        "question": "Engine failure procedure?",
        "debug": True
    }).json())
except Exception as e:
    print("Error:", e)
