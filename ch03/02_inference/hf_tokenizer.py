"""Hugging Face 토크나이저로 토큰 수를 확인한다."""
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    # 모델과 짝을 이루는 토크나이저를 내려받아 준비한다.
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    text = "GPU는 추론을 빠르게 한다"

    ids = tok.encode(text)                 # 문장 -> 번호 목록
    pieces = tok.convert_ids_to_tokens(ids)  # 번호 -> 조각

    print("원래 문장 :", text)
    print("글자 수   :", len(text))
    print("토큰 수   :", len(ids))
    print("조각 목록 :", pieces)
    print("번호 목록 :", ids)
    print("되돌리기  :", tok.decode(ids))


if __name__ == "__main__":
    main()
