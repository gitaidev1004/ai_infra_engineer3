"""실제 모델의 토크나이저로 문장별 토큰 수를 센다."""
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

SAMPLES = [
    "안녕하세요.",
    "GPU 서버의 메모리 사용량을 확인해 주세요.",
    "Please check the GPU memory usage of the server.",
]


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    print(f"모델      : {MODEL_ID}")
    print(f"사전 크기 : {tok.vocab_size:,} 개")
    print()
    print(f"{'글자':>5} {'토큰':>5}  문장")
    print("-" * 56)

    for text in SAMPLES:
        ids = tok.encode(text)
        print(f"{len(text):>5} {len(ids):>5}  {text}")


if __name__ == "__main__":
    main()
