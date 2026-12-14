"""OpenAI 호환 API로 대화를 주고받는 클라이언트."""
import sys
import time
sys.path.append("../03_frameworks")   # 설정 모듈을 찾기 위한 경로 추가

import backend_config
from openai import OpenAI

conf = backend_config.load()
print(f"[연결] {conf['name']} · {conf['base_url']} · {conf['model']}")

# api_key는 vLLM이 검사하지 않더라도 비우면 라이브러리가 오류를 낸다.
client = OpenAI(base_url=conf["base_url"], api_key=conf["api_key"])

t0 = time.perf_counter()
res = client.chat.completions.create(
    model=conf["model"],
    messages=[
        {"role": "system", "content": "너는 한국어로만 답하는 전문가다."},
        {"role": "user", "content": "연속 배칭을 두 문장으로 설명해 줘"},
    ],
    max_tokens=120,
    temperature=0.3,
)
spent = (time.perf_counter() - t0) * 1000

print("\n[답]", res.choices[0].message.content)
print(f"[토큰] 보냄 {res.usage.prompt_tokens} / "
      f"받음 {res.usage.completion_tokens}")
print(f"[시간] {spent:.0f}ms, 초당 "
      f"{res.usage.completion_tokens / (spent / 1000):.1f}토큰")
