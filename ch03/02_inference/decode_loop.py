"""Decode 루프가 어떻게 도는지 눈으로 확인하는 예제."""

# 아주 작은 '확률표'이다. 진짜 모델은 이 표를 수십억 개의 숫자로 계산해 낸다.
NEXT = {
    "대한민국 의 수도 는":            [("서울", 0.86), ("부산", 0.04), ("어디", 0.03)],
    "대한민국 의 수도 는 서울":        [("입니", 0.72), ("이고", 0.15), ("이다", 0.09)],
    "대한민국 의 수도 는 서울 입니":   [("다", 0.95), ("까", 0.03), ("다만", 0.01)],
    "대한민국 의 수도 는 서울 입니 다": [("<eos>", 0.91), (".", 0.06), ("!", 0.02)],
}

EOS = "<eos>"            # 생성을 끝내라는 신호 토큰


def predict(tokens: list[str]) -> list[tuple[str, float]]:
    """지금까지의 토큰을 보고 다음 토큰 후보를 돌려준다."""
    key = " ".join(tokens)
    return NEXT.get(key, [(EOS, 1.0)])


def generate(prompt_tokens: list[str], max_new: int = 10) -> list[str]:
    """끝 표시가 나오거나 max_new에 닿을 때까지 한 토큰씩 붙인다."""
    tokens = list(prompt_tokens)
    for step in range(1, max_new + 1):
        candidates = predict(tokens)
        best, prob = max(candidates, key=lambda c: c[1])      # 가장 높은 확률
        print(f"[{step}회차] 입력 {len(tokens):2d}토큰 -> "
              f"선택 '{best}' (확률 {prob:.0%})  KV칸 {len(tokens) + 1}")
        if best == EOS:
            print("        끝 표시를 만나 생성을 멈춘다.")
            break
        tokens.append(best)
    return tokens


def main() -> None:
    prompt = ["대한민국", "의", "수도", "는"]
    print("질문 토큰 :", prompt)
    print("-" * 56)
    result = generate(prompt)
    print("-" * 56)
    print("최종 토큰 :", result)
    print("완성 문장 :", "".join(result))


if __name__ == "__main__":
    main()
