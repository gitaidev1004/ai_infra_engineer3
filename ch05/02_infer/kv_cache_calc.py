"""모델별 KV 캐시 크기를 계산하고, 남은 메모리로 몇 명을 받을 수 있는지 구한다."""
import unicodedata

# (모델 이름, 층 수, KV 헤드 수, 헤드 차원, 가중치 크기 GiB)
MODELS = [("Llama-3 8B (GQA)", 32, 8, 128, 15.0),
          ("Llama-2 7B (MHA)", 32, 32, 128, 12.6),
          ("Qwen2.5 14B (GQA)", 48, 8, 128, 27.5),
          ("Mistral 7B (GQA)", 32, 8, 128, 13.5)]

GPU_GIB = 24.0          # GPU 전체 메모리
RESERVE_GIB = 1.5       # 활성값과 여유로 남겨 두는 양
TOKENS = 2048           # 요청 한 건이 쓰는 평균 토큰 수
DTYPE_BYTES = 2         # FP16은 숫자 하나에 2바이트


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def kv_bytes_per_token(layers, kv_heads, head_dim,
                       dtype_bytes=DTYPE_BYTES):
    """토큰 한 개가 쓰는 KV 캐시 크기(바이트). K와 V 두 벌이라 2를 곱한다."""
    return 2 * layers * kv_heads * head_dim * dtype_bytes


print(f"GPU {GPU_GIB:.0f}GiB · 여유 {RESERVE_GIB:.1f}GiB · "
      f"요청당 {TOKENS}토큰 · FP16 기준\n")
print(pad("모델", 22) + "토큰당KV   요청당KV   남는메모리  동시 요청")
print("-" * 68)
for name, layers, kv_heads, head_dim, weight in MODELS:
    per_tok = kv_bytes_per_token(layers, kv_heads, head_dim)
    per_req = per_tok * TOKENS / 1024 ** 3                 # GiB로 바꾼다
    free = GPU_GIB - weight - RESERVE_GIB
    seats = int(free / per_req) if free > 0 else 0
    seat_text = f"{seats:6d}건" if free > 0 else "  올라가지 않음"
    print(pad(name, 22)
          + f"{per_tok / 1024:7.0f}KiB {per_req * 1024:8.0f}MiB "
            f"{free:9.1f}GiB {seat_text}")

print("\n[같은 모델에서 설정을 바꾸면 얼마나 달라지는가] — Llama-3 8B 기준")
base = kv_bytes_per_token(32, 8, 128)
cases = [("기본 (FP16 KV, 2048토큰)", base, 2048),
         ("KV만 FP8로 (절반)", base // 2, 2048),
         ("최대 길이를 1024로", base, 1024),
         ("둘 다 적용", base // 2, 1024)]
free = GPU_GIB - 15.0 - RESERVE_GIB
for label, per_tok, tokens in cases:
    per_req = per_tok * tokens / 1024 ** 3
    print(pad("  " + label, 32)
          + f"요청당 {per_req * 1024:6.0f}MiB → 동시 {int(free / per_req):3d}건")
