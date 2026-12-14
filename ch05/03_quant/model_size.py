"""자료형을 바꾸면 모델 크기와 GPU 적재 가능 여부가 어떻게 달라지는지 계산한다."""
import unicodedata

# (자료형 이름, 매개변수 하나가 차지하는 비트 수, 품질 손실 메모)
DTYPES = [("FP32", 32, "손실 없음 (학습 기준)"),
          ("FP16", 16, "사실상 손실 없음"),
          ("BF16", 16, "사실상 손실 없음"),
          ("INT8", 8, "아주 작은 손실"),
          ("INT4", 4, "작은 손실 (체감 가능)")]

MODELS = [("1.5B", 1.5), ("8B", 8.0), ("14B", 14.0),
          ("32B", 32.0), ("70B", 70.0)]
GPU_GIB = 24.0
RESERVE_GIB = 3.0        # KV 캐시와 여유로 남겨 둘 양


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def weight_gib(params_b, bits):
    """매개변수 수(10억 단위)와 비트 수로 가중치 크기(GiB)를 구한다."""
    return params_b * 1e9 * bits / 8 / 1024 ** 3


print(f"GPU {GPU_GIB:.0f}GiB 한 장에 올릴 수 있는가 "
      f"(KV 캐시용 {RESERVE_GIB:.0f}GiB를 남긴다)\n")

print(pad("모델", 8) + "".join(pad(d[0], 12) for d in DTYPES))
print("-" * 68)
for mname, params in MODELS:
    cells = []
    for _dname, bits, _note in DTYPES:
        g = weight_gib(params, bits)
        mark = "O" if g + RESERVE_GIB <= GPU_GIB else "X"
        cells.append(pad(f"{g:6.1f}GiB{mark}", 12))
    print(pad(mname, 8) + "".join(cells))

print("\nO = 올라간다, X = 메모리가 모자란다\n")
print(pad("자료형", 10) + pad("비트", 8) + pad("8B 모델", 12) + "품질")
print("-" * 60)
for dname, bits, note in DTYPES:
    print(pad(dname, 10) + pad(f"{bits}비트", 8)
          + pad(f"{weight_gib(8.0, bits):.1f}GiB", 12) + note)

base = weight_gib(8.0, 16)
cut = weight_gib(8.0, 4)
print(f"\n8B 모델을 FP16에서 INT4로 바꾸면 {base:.1f}GiB → {cut:.1f}GiB로, "
      f"{(1 - cut / base) * 100:.0f}% 줄어든다.")
print(f"남는 {base - cut:.1f}GiB를 KV 캐시로 돌리면 "
      f"동시 처리 수를 {int((base - cut) * 1024 / 256)}건 더 늘릴 수 있다.")
