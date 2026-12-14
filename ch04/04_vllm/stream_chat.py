"""OpenAI 호환 스트리밍으로 답을 한 글자씩 받아 출력한다."""
import sys
import time
sys.path.append("../03_frameworks")

import backend_config
from openai import OpenAI

conf = backend_config.load()
client = OpenAI(base_url=conf["base_url"], api_key=conf["api_key"])
print(f"[연결] {conf['name']} · {conf['model']}")
print("[답] ", end="", flush=True)

t0 = time.perf_counter()
first_ms = None
count = 0

stream = client.chat.completions.create(
    model=conf["model"],
    messages=[{"role": "user",
               "content": "GPU 서빙의 장점을 세 가지만 짧게 알려 줘"}],
    max_tokens=150,
    stream=True,                       # ← 이 한 줄이 전부이다
)

for chunk in stream:
    piece = chunk.choices[0].delta.content
    if not piece:                      # 첫 조각과 끝 조각은 비어 있다
        continue
    if first_ms is None:
        first_ms = (time.perf_counter() - t0) * 1000
    count += 1
    print(piece, end="", flush=True)   # 줄바꿈 없이 이어 붙인다

total_ms = (time.perf_counter() - t0) * 1000
print(f"\n\n[첫 토큰] {first_ms:.0f}ms")
print(f"[전체]   {total_ms:.0f}ms, 토큰 {count}개, "
      f"초당 {count / (total_ms / 1000):.1f}토큰")
