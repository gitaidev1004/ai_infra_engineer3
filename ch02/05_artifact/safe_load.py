"""모델 파일을 안전하게 읽어 오는 함수 모음."""
import hashlib
from pathlib import Path

import torch

from sd_tools import strip_prefix

KNOWN_PREFIXES = ["module.", "_orig_mod.", "model."]

def file_hash(path: Path, chunk: int = 1 << 20) -> str:
    """파일의 SHA-256 지문을 구한다. 1MB씩 나누어 읽는다."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()

def extract_state(obj) -> dict:
    """읽어 온 객체에서 state_dict를 찾아 꺼낸다."""
    if not isinstance(obj, dict):
        raise TypeError("state_dict 형식이 아니다.")
    # 체크포인트라면 한 겹 안에 들어 있다.
    for key in ("model_state_dict", "state_dict", "model"):
        if key in obj and isinstance(obj[key], dict):
            return obj[key]
    return obj

def auto_strip(state: dict) -> dict:
    """알려진 접두사가 붙어 있으면 자동으로 떼어 낸다."""
    first = next(iter(state), "")
    for prefix in KNOWN_PREFIXES:
        if first.startswith(prefix):
            print(f"  [안내] 접두사 '{prefix}' 를 떼어 냈다.")
            return strip_prefix(state, prefix)
    return state

def load_weights(path, model: torch.nn.Module,
                 trusted: bool = False) -> torch.nn.Module:
    """파일을 읽어 모델에 가중치를 끼운다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"모델 파일이 없다: {path.resolve()}")

    print(f"[적재] {path.name}  지문 {file_hash(path)[:16]}...")
    raw = torch.load(path, map_location="cpu", weights_only=not trusted)
    model.load_state_dict(auto_strip(extract_state(raw)))
    model.eval()
    return model
