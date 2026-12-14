"""토크나이저가 하는 일을 눈으로 확인하는 아주 작은 예제."""

# 조각 사전 — 조각(subword)마다 고정된 번호를 붙여 둔 표이다.
VOCAB = {
    "<unk>": 0, "GPU": 101, "는": 102, "추론": 103, "을": 104,
    "빠르": 105, "게": 106, "한다": 107, "메모리": 108, "가": 109,
    "부족": 110, "하다": 111, "모델": 112, "서빙": 113, ".": 114,
}

# 긴 조각부터 먼저 맞춰 보아야 한다. "추론"이 "추"보다 먼저 와야 하기 때문이다.
PIECES = sorted(VOCAB.keys(), key=len, reverse=True)


def encode(text: str) -> list[int]:
    """문장을 조각으로 나눈 뒤 번호 목록으로 바꾼다."""
    ids = []
    i = 0
    while i < len(text):
        if text[i] == " ":          # 공백은 건너뛴다
            i += 1
            continue
        for piece in PIECES:
            if piece != "<unk>" and text.startswith(piece, i):
                ids.append(VOCAB[piece])
                i += len(piece)
                break
        else:                        # 사전에 없는 글자
            ids.append(VOCAB["<unk>"])
            i += 1
    return ids


def tokenize(text: str) -> list[str]:
    """번호가 아니라 조각 자체를 보고 싶을 때 쓴다."""
    rev = {v: k for k, v in VOCAB.items()}
    return [rev[i] for i in encode(text)]


def decode(ids: list[int]) -> str:
    """번호 목록을 다시 문장으로 되돌린다."""
    rev = {v: k for k, v in VOCAB.items()}
    return "".join(rev.get(i, "<unk>") for i in ids)


def main() -> None:
    samples = ["GPU는 추론을 빠르게 한다",
               "메모리가 부족하다",
               "모델 서빙 GPU"]
    for text in samples:
        ids = encode(text)
        print("원래 문장 :", text)
        print("조각 목록 :", tokenize(text))
        print("번호 목록 :", ids)
        print("토큰 개수 :", len(ids), "개")
        print("되돌리기 :", decode(ids))
        print("-" * 52)


if __name__ == "__main__":
    main()
