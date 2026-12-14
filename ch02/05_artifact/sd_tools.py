"""state_dict를 검사하고 손보는 도구 모음."""
from collections import OrderedDict

def strip_prefix(state: dict, prefix: str = "module.") -> OrderedDict:
    """열쇠 앞에 붙은 접두사를 떼어 낸다."""
    return OrderedDict(
        (k[len(prefix):] if k.startswith(prefix) else k, v)
        for k, v in state.items())

def drop_keys(state: dict, patterns: list[str]) -> OrderedDict:
    """지정한 문자열이 들어간 열쇠를 빼고 돌려준다."""
    return OrderedDict((k, v) for k, v in state.items()
                       if not any(p in k for p in patterns))

def to_half(state: dict) -> OrderedDict:
    """소수 자료형만 float16으로 바꿔 파일 크기를 절반으로 줄인다."""
    # 정수형(num_batches_tracked 등)은 그대로 두어야 한다.
    return OrderedDict(
        (k, v.half() if v.is_floating_point() else v)
        for k, v in state.items())

def summarize(state: dict) -> dict:
    """state_dict의 전체 규모를 요약한다."""
    nbytes = sum(v.numel() * v.element_size() for v in state.values())
    return {"keys": len(state),
            "params": sum(v.numel() for v in state.values()),
            "mb": round(nbytes / 1024 ** 2, 3),
            "dtypes": sorted({str(v.dtype) for v in state.values()})}
