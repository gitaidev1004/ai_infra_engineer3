"""내 GPU에 어떤 크기의 LLM이 들어가는지 계산해 주는 프로그램."""
import sys
BYTES_PER_PARAM = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0, "int4": 0.5}
OVERHEAD = 1.2          # KV 캐시와 작업 공간을 위한 여유 배수
CANDIDATES = [("Qwen2.5-0.5B-Instruct", 0.5, "CPU로도 돌릴 만하다"),
              ("Qwen2.5-1.5B-Instruct", 1.5, "실습 기본값. 8GB에 넉넉하다"),
              ("Qwen2.5-3B-Instruct", 3.0, "품질이 눈에 띄게 좋아진다"),
              ("Qwen2.5-7B-Instruct", 7.0, "12GB는 4비트로만 올라간다"),
              ("Qwen2.5-14B-Instruct", 14.0, "24GB 이상이 필요하다")]
def kv_cache_gb(params_b, max_tokens=4096, batch=8, precision="fp16"):
    """KV 캐시 크기를 어림한다(층수와 폭을 크기에서 추정)."""
    layers = max(12, int(round(10 * params_b ** 0.4)))
    hidden = max(768, int(round(1024 * params_b ** 0.35)))
    per_token = 2 * layers * hidden * BYTES_PER_PARAM[precision]
    return per_token * max_tokens * batch / 1024 ** 3
def need_gb(params_b, precision="fp16"):   # 가중치 + KV 캐시 + 여유
    weight = params_b * 1e9 * BYTES_PER_PARAM[precision] / 1024 ** 3
    return (weight + kv_cache_gb(params_b, precision=precision)) * OVERHEAD
def recommend(vram_gb):   # FP16부터 시도해 먼저 들어가는 정밀도를 고른다
    return [(name, size, next((p for p in ("fp16", "int8", "int4")
                               if need_gb(size, p) <= vram_gb), None), note)
            for name, size, note in CANDIDATES]
def main():
    vram = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    print(f"=== 쓸 수 있는 VRAM {vram:.1f} GB 기준 모델 선정표 ===")
    rows = recommend(vram)
    for name, size, best, note in rows:
        print(f" {name:<26}{size:>5.1f}B{need_gb(size):>11.1f}GB"
              f"{best or '불가':>12}")
    fits = [r for r in rows if r[2]]
    if fits:
        name, size, best, note = fits[-1]      # 들어가는 것 중 가장 큰 모델
        print(f" 추천 : {name} ({best}) — {note}")
    else:
        print(" 추천 : GPU로는 어렵다. CPU로 0.5B 모델을 쓴다.")
    return 0
if __name__ == "__main__":
    sys.exit(main())
