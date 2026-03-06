import requests
import time

URL = "http://127.0.0.1:8000/predict"

example_note = "55-year-old male admitted for acute appendicitis. Laparoscopic appendectomy performed without complications. Past history: hypertension."

def run():
    payload = {"clinical_note": example_note}
    t0 = time.time()
    r = requests.post(URL, json=payload, timeout=120)
    dt = time.time() - t0
    print("Status:", r.status_code)
    try:
        print(r.json())
    except Exception:
        print(r.text)
    print("Elapsed:", dt)

if __name__ == '__main__':
    run()
