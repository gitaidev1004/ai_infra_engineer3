"""대화가 길어질수록 KV Cache가 얼마나 커지는지 보여 준다."""

GB = 1024 ** 3
KB = 1024

LAYERS = 32          # Transformer 블록 수
KV_HEADS = 8         # KV 헤드 수 (Llama 3 8B 기준)
HEAD_DIM = 128       # 헤드 하나의 차원
BYTES = 2            # FP16이므로 숫자 1개가 2바이트


def per_token_kb() -> float:
    """토큰 1개가 KV Cache에서 차지하는 크기(KB)."""
    return 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES / KB


def total_gb(seq_len: int, batch: int) -> float:
    """길이 seq_len인 대화 batch건의 KV Cache 총량(GB)."""
    return per_token_kb() * KB * seq_len * batch / GB


def main() -> None:
    print(f"토큰 1개당 KV Cache : {per_token_kb():.0f} KB")
    print()
    print(f"{'대화 길이':>10} {'1건':>9} {'8건':>9} {'32건':>9} {'64건':>9}")
    print("-" * 50)
    for seq in (512, 1024, 2048, 4096, 8192, 16384):
        row = "  ".join(f"{total_gb(seq, b):7.2f}GB" for b in (1, 8, 32, 64))
        print(f"{seq:>10}  {row}")
    print()
    free = 24.0 - 14.9 - 2.5          # 24GB GPU에서 가중치와 작업공간을 뺀 여유
    print(f"24GB GPU의 KV Cache 여유 : 약 {free:.1f} GB")
    for seq in (2048, 4096):
        max_batch = int(free / total_gb(seq, 1))
        print(f"  길이 {seq:>5} 기준 동시 처리 한도 : 약 {max_batch}건")


if __name__ == "__main__":
    main()
