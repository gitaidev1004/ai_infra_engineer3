"""모델과 GPU 수를 넣으면 어떤 병렬화 구성이 가능한지 계산한다."""
import unicodedata

PARAMS_B = 70.0          # 모델 매개변수 (10억 단위)
BITS = 16                # 가중치 자료형 비트 수
LAYERS = 80              # 모델의 층 수
GPU_GIB = 80.0           # GPU 한 장의 메모리
RESERVE_GIB = 8.0        # KV 캐시와 여유로 남겨 둘 양
GPU_COUNTS = [1, 2, 4, 8]


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def weight_gib(params_b, bits):
    """가중치 전체 크기를 GiB로 구한다."""
    return params_b * 1e9 * bits / 8 / 1024 ** 3


total = weight_gib(PARAMS_B, BITS)
usable = GPU_GIB - RESERVE_GIB

print(f"모델 {PARAMS_B:.0f}B / {BITS}비트 → 가중치 {total:.1f}GiB")
print(f"GPU {GPU_GIB:.0f}GiB 중 가중치에 쓸 수 있는 공간 {usable:.1f}GiB\n")

print(pad("GPU 수", 9) + pad("방식", 22) + "장당 가중치   올라가나   통신량")
print("-" * 70)
for n in GPU_COUNTS:
    per = total / n
    ok = "가능" if per <= usable else "불가"
    if n == 1:
        way, comm = "단일 GPU", "없음"
    else:
        way, comm = f"텐서 병렬 TP={n}", f"층마다 {n}장이 주고받음"
    print(pad(f"{n}장", 9) + pad(way, 22)
          + f"{per:9.1f}GiB{ok:>9}   {comm}")

print("\n[같은 8장을 어떻게 나눌 것인가]")
print(pad("구성", 14) + pad("장당 가중치", 14) + pad("맡는 층", 10) + "특징")
print("-" * 70)
# (이름, 텐서 병렬 수, 파이프라인 병렬 수, 설명)
plans = [("TP=8, PP=1", 8, 1, "지연이 가장 짧다 · 통신이 가장 많다"),
         ("TP=4, PP=2", 4, 2, "균형형 · 서버 한 대 안에서 쓰기 좋다"),
         ("TP=2, PP=4", 2, 4, "통신이 적다 · 층 사이 대기가 생긴다"),
         ("TP=1, PP=8", 1, 8, "통신이 가장 적다 · 지연이 가장 길다")]
for name, tp, pp, note in plans:
    per = total / (tp * pp)
    print(pad(name, 14) + pad(f"{per:.1f}GiB", 14)
          + pad(f"{LAYERS // pp}층", 10) + note)

print(f"\n층 {LAYERS}개를 PP=2로 나누면 GPU마다 {LAYERS // 2}층씩 맡는다.")
print("권장: 서버 한 대 안에서는 TP를 올리고, 서버를 넘어갈 때만 PP를 쓴다.")
