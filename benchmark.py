import time
import json
import urllib.request

url = "http://localhost:8080/v1/chat/completions"

def run_benchmark(prompt):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "stream": True
    }
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), headers=headers, method='POST')
    
    start_time = time.time()
    try:
        with urllib.request.urlopen(req) as response:
            first_token_time = None
            prefill_latency = 0.0
            tokens = 0
            
            while True:
                char = response.read(1)
                if not char:
                    break
                if first_token_time is None:
                    first_token_time = time.time()
                    prefill_latency = (first_token_time - start_time) * 1000.0 # ms
                if char in (b' ', b'\n'):
                    tokens += 1
                
            end_time = time.time()
            decode_duration = end_time - first_token_time if first_token_time else 0.01
            tokens_per_sec = tokens / decode_duration
            total_time = end_time - start_time
            
            return prefill_latency, tokens_per_sec, total_time, tokens
    except Exception as e:
        print(f"Error querying endpoint: {e}")
        return 0.0, 0.0, 0.0, 0

if __name__ == "__main__":
    print("Starting queries...")
    
    p1, t1, d1, c1 = run_benchmark("Analyze image: test_image.png")
    print(f"Query 1 (Cache Miss)  | Prefill: {p1:6.2f} ms | Decode: {t1:6.2f} tok/s | Total: {d1:5.2f} s | Tokens: {c1}")
    
    p2, t2, d2, c2 = run_benchmark("Analyze image: test_image.png")
    print(f"Query 2 (Cache Hit)   | Prefill: {p2:6.2f} ms | Decode: {t2:6.2f} tok/s | Total: {d2:5.2f} s | Tokens: {c2}")
    
    p3, t3, d3, c3 = run_benchmark("explain quantum computing")
    print(f"Query 3 (Reasoning)   | Prefill: {p3:6.2f} ms | Decode: {t3:6.2f} tok/s | Total: {d3:5.2f} s | Tokens: {c3}")
