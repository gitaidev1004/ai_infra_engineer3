"""한글/영문 글자 수로 토큰 수를 어림잡는 계산기."""

# 경험적으로 알려진 값이다. 모델마다 조금씩 다르다.
CHARS_PER_TOKEN_KO = 1.5     # 한글은 글자 1.5개가 토큰 1개쯤
CHARS_PER_TOKEN_EN = 4.0     # 영문은 글자 4개가 토큰 1개쯤


def is_hangul(ch: str) -> bool:
    """글자 하나가 한글인지 판별한다."""
    return "\uac00" <= ch <= "\ud7a3"


def estimate_tokens(text: str) -> int:
    """문장을 보고 토큰 수를 어림잡는다."""
    ko = sum(1 for ch in text if is_hangul(ch))
    en = len(text) - ko
    return round(ko / CHARS_PER_TOKEN_KO + en / CHARS_PER_TOKEN_EN)


def main() -> None:
    samples = [
        "안녕하세요. 오늘 날씨를 알려 주세요.",
        "Please summarize the following document in three sentences.",
        "GPU 서버의 메모리 사용량을 확인하는 방법을 단계별로 설명해 주세요.",
    ]
    print(f"{'글자수':>6} {'예상토큰':>8}  문장")
    print("-" * 64)
    for text in samples:
        print(f"{len(text):>6} {estimate_tokens(text):>8}  {text[:34]}")


if __name__ == "__main__":
    main()
