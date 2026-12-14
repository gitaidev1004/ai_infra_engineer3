"""GPU 메모리 상태를 측정하고 보기 좋게 출력하는 도구 모음."""
import torch

MB, GB = 1024 * 1024, 1024 ** 3

def pick_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")

def snapshot() -> dict:
    """현재 GPU 메모리 상태를 사전으로 돌려준다."""
    if not torch.cuda.is_available():
        return {"gpu": False}
    free_b, _ = torch.cuda.mem_get_info()
    return {"gpu": True,
            "allocated_mb": torch.cuda.memory_allocated() / MB,
            "reserved_mb": torch.cuda.memory_reserved() / MB,
            "peak_mb": torch.cuda.max_memory_allocated() / MB,
            "free_gb": free_b / GB}

def report(tag: str = "") -> None:
    """한 줄짜리 메모리 보고를 출력한다."""
    d = snapshot()
    if not d["gpu"]:
        print(f"{tag:<22} (CPU 모드 — GPU 메모리가 없다)")
        return
    print(f"{tag:<22} 사용 {d['allocated_mb']:8.1f}MB  "
          f"확보 {d['reserved_mb']:8.1f}MB  "
          f"최고 {d['peak_mb']:8.1f}MB  남음 {d['free_gb']:5.2f}GB")

def reset_peak() -> None:
    """최고치 기록을 0으로 되돌린다. 구간별 측정에 쓴다."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def free_cache() -> None:
    """쓰지 않는 구역을 드라이버에 돌려준다."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    device = pick_device()
    report("① 시작")
    big = torch.randn(2048, 2048, device=device)   # 정확히 16MB
    report("② 16MB Tensor 생성")
    result = big @ big                              # 결과도 16MB
    report("③ 행렬 곱셈 수행")
    del big, result
    report("④ 변수 삭제")
    free_cache()
    report("⑤ 캐시 반환")
