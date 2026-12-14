"""진짜 LLM과 같은 모양으로 동작하는 연습용 가짜 모델."""
import time

WORDS = ("GPU 서빙은 요청을 모아 한 번에 계산하는 방식으로 "
         "처리량을 높이는 기술이다").split()

class FakeLLM:

    def __init__(self, name: str = "demo-1b") -> None:
        self.name = name
        self.ready = False

    def load(self) -> None:
        print(f"[모델] {self.name} 가중치를 읽는 중...")
        time.sleep(1.5)            # 실제 모델은 수십 초가 걸린다
        self.ready = True
        print(f"[모델] {self.name} 준비 완료")

    def unload(self) -> None:
        self.ready = False
        print(f"[모델] {self.name} 내림")
    def generate(self, prompt: str, max_tokens: int = 32) -> list[str]:
        out = []
        for i in range(min(max_tokens, len(WORDS))):
            time.sleep(0.12)
            out.append(WORDS[i])
        return out
