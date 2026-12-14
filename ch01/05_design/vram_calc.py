"""모델을 서비스하는 데 필요한 VRAM을 어림 계산하는 프로그램."""

# 자료형별 파라미터 하나의 크기(바이트)
BYTES_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

GB = 1024 ** 3          # 1기가바이트의 바이트 수


def weight_size_gb(params_billion: float, dtype: str) -> float:
    """모델 가중치가 차지하는 용량을 GB 단위로 돌려준다."""
    per_param = BYTES_PER_PARAM[dtype]
    total_bytes = params_billion * 1e9 * per_param
    return total_bytes / GB


def kv_cache_gb(layers: int, kv_dim: int, tokens: int,
                concurrency: int, dtype: str = "fp16") -> float:
    """KV 캐시가 차지하는 용량을 GB 단위로 돌려준다.

    layers      : 트랜스포머 층 수
    kv_dim      : KV 헤드 수 × 헤드 차원
    tokens      : 요청 하나의 입력 + 출력 토큰 수
    concurrency : 동시에 처리할 요청 수
    """
    per_param = BYTES_PER_PARAM[dtype]

    # K와 V 두 벌이 필요하므로 2를 곱한다.
    per_token = layers * kv_dim * 2 * per_param
    total_bytes = per_token * tokens * concurrency
    return total_bytes / GB


def total_vram_gb(weight: float, kv: float,
                  overhead_ratio: float = 0.15,
                  margin_ratio: float = 0.20) -> float:
    """작업 공간과 여유분까지 더한 권장 VRAM을 돌려준다."""
    workspace = weight * overhead_ratio
    subtotal = weight + kv + workspace
    return subtotal * (1 + margin_ratio)


def main() -> None:
    """8B 모델을 50명이 동시에 쓰는 경우를 계산해 본다."""
    weight = weight_size_gb(params_billion=8.0, dtype="fp16")
    kv = kv_cache_gb(layers=32, kv_dim=1024,
                     tokens=2500, concurrency=50)
    total = total_vram_gb(weight, kv)

    print("모델 가중치   : %6.1f GB" % weight)
    print("KV 캐시       : %6.1f GB" % kv)
    print("권장 VRAM     : %6.1f GB" % total)
    print()

    # 후보 GPU에 올라가는지 확인한다.
    candidates = {
        "RTX 4090 24GB": 24,
        "L40S 48GB": 48,
        "A100 40GB": 40,
        "A100 80GB": 80,
        "H100 80GB": 80,
    }
    for name, vram in candidates.items():
        need = -(-total // vram)      # 올림 나눗셈
        print("%-16s → %d장 필요" % (name, int(need)))


if __name__ == "__main__":
    main()
