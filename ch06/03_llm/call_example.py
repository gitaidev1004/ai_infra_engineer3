"""OpenAI 라이브러리로 우리 게이트웨이를 불러 쓰는 예제."""
import os
from openai import OpenAI
client = OpenAI(base_url=os.environ.get("LLM_BASE",
                                        "http://127.0.0.1:8200/v1"),
                api_key="not-needed")   # 집 안에서 쓰므로 열쇠가 없다
def ask(question, stream=False):   # 질문 하나를 보내고 답을 돌려준다
    kwargs = {"model": "Qwen2.5-1.5B-Instruct", "max_tokens": 200,
              "messages": [{"role": "user", "content": question}]}
    if not stream:
        return client.chat.completions.create(**kwargs).choices[0].message.content
    for chunk in client.chat.completions.create(stream=True, **kwargs):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    print()
if __name__ == "__main__":
    print(ask("TTFT가 무엇인지 두 문장으로 설명해라"))
    ask("vLLM의 장점을 한 문장으로 말해라", stream=True)
