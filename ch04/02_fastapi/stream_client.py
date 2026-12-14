"""스트리밍 응답을 한 토큰씩 받아 화면에 이어 붙이는 클라이언트."""
import json
import sys
import time

import httpx

URL = "http://127.0.0.1:8000/v1/generate/stream"
BODY = {"prompt": "스트리밍을 설명해 줘", "max_tokens": 8}
t0, first_ms = time.perf_counter(), None

with httpx.stream("POST", URL, json=BODY, timeout=60.0) as res:
    for line in res.iter_lines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            print()
            break
        if first_ms is None:
            first_ms = (time.perf_counter() - t0) * 1000
        sys.stdout.write(json.loads(payload)["token"])
        sys.stdout.flush()      # 버퍼에 쌓지 말고 즉시 찍는다

print(f"첫 토큰 {first_ms:.0f}ms, 전체 "
      f"{(time.perf_counter() - t0) * 1000:.0f}ms")
