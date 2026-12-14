"""LLM이 GPU 메모리를 얼마나 쓰는지 계산해 주는 작은 계산기."""

GB = 1024 ** 3                      # 1GB는 1024를 세 번 곱한 바이트 수이다

# 정밀도 이름 -> 숫자 1개가 차지하는 바이트 수
BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "int4": 0.5}


def weight_gb(params_b: float, dtype: str) -> float:
    """가중치가 차지하는 메모리(GB)를 구한다. params_b는 10억 개 단위이다."""
    return params_b * 1e9 * BYTES[dtype] / GB


def kv_per_token_kb(layers: int, kv_heads: int, head_dim: int,
                    dtype: str = "fp16") -> float:
    """토큰 1개가 KV Cache에서 차지하는 크기(KB)를 구한다."""
    size = 2 * layers * kv_heads * head_dim * BYTES[dtype]   # 2는 K와 V
    return size / 1024


def kv_gb(layers: int, kv_heads: int, head_dim: int,
          seq_len: int, batch: int, dtype: str = "fp16") -> float:
    """동시 요청 batch개가 seq_len 길이일 때의 KV Cache 총량(GB)."""
    per_token = kv_per_token_kb(layers, kv_heads, head_dim, dtype) * 1024
    return per_token * seq_len * batch / GB


def report(name: str, params_b: float, layers: int, kv_heads: int,
           head_dim: int, dtype: str, seq_len: int, batch: int,
           gpu_gb: float) -> None:
    """한 모델에 대한 계산 결과를 보기 좋게 출력한다.
       가중치는 dtype을 따르지만, KV Cache는 보통 FP16으로 둔다."""
    w = weight_gb(params_b, dtype)
    k = kv_gb(layers, kv_heads, head_dim, seq_len, batch, "fp16")
    extra = w * 0.10 + 1.0           # 활성값과 작업 공간을 넉넉히 잡은 값
    total = w + k + extra
    print("=" * 58)
    print(f"모델 : {name}  ({params_b}B, {dtype})")
    print(f"  가중치            : {w:8.2f} GB")
    print(f"  토큰 1개당 KV     : {kv_per_token_kb(layers, kv_heads, head_dim):8.1f} KB")
    print(f"  KV Cache          : {k:8.2f} GB  (길이 {seq_len} x 동시 {batch}건)")
    print(f"  활성값·작업 공간  : {extra:8.2f} GB")
    print(f"  합계              : {total:8.2f} GB  /  GPU {gpu_gb:.0f} GB")
    if total <= gpu_gb:
        print(f"  판정              : 올라간다 (여유 {gpu_gb - total:.2f} GB)")
    else:
        print(f"  판정              : 부족하다 ({total - gpu_gb:.2f} GB 모자람)")


def main() -> None:
    # Llama 2 7B 계열 — 층 32개, KV 헤드 32개, 헤드 차원 128
    report("Llama-2-7B", 7.0, 32, 32, 128, "fp16", 2048, 8, 24)
    report("Llama-2-7B", 7.0, 32, 32, 128, "int4", 2048, 8, 24)
    # Llama 3 8B 계열 — KV 헤드를 8개로 줄인 구조(GQA)
    report("Llama-3-8B", 8.0, 32, 8, 128, "fp16", 2048, 8, 24)
    report("Llama-3-8B", 8.0, 32, 8, 128, "fp16", 4096, 32, 24)


if __name__ == "__main__":
    main()
