"""모델을 버전별로 저장하고 꺼내 쓰는 저장소."""
import json
from datetime import datetime
from pathlib import Path

import torch

from safe_load import file_hash
from sd_tools import summarize

ROOT = Path("model_store")
CURRENT, MODEL_FILE, META_FILE = "CURRENT", "model.pth", "meta.json"

def version_dir(name: str, version: str) -> Path:
    return ROOT / name / version

def save_version(model, name: str, version: str, note: str = "") -> Path:
    """모델을 버전 폴더에 저장하고 설명서를 함께 남긴다."""
    folder = version_dir(name, version)
    if folder.exists():       # 한 번 올린 버전은 덮어쓸 수 없다
        raise FileExistsError(f"{name} {version} 은 이미 있다.")
    folder.mkdir(parents=True)

    state = model.state_dict()
    torch.save(state, folder / MODEL_FILE)
    meta = {"name": name, "version": version, "note": note,
            "arch": type(model).__name__,
            "sha256": file_hash(folder / MODEL_FILE),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "torch": torch.__version__}
    meta.update(summarize(state))
    (folder / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return folder

def read_meta(name: str, version: str) -> dict:
    return json.loads((version_dir(name, version) / META_FILE)
                      .read_text(encoding="utf-8"))

def list_versions(name: str) -> list[str]:
    folder = ROOT / name
    return sorted(p.name for p in folder.iterdir()
                  if p.is_dir()) if folder.exists() else []

def set_current(name: str, version: str) -> None:
    """운영에 쓸 버전을 지정한다. 글자 몇 개만 바꾸면 끝난다."""
    if not version_dir(name, version).exists():
        raise FileNotFoundError(f"{name} {version} 이 없다.")
    (ROOT / name / CURRENT).write_text(version, encoding="utf-8")

def get_current(name: str) -> str | None:
    marker = ROOT / name / CURRENT
    return marker.read_text(encoding="utf-8").strip() if marker.exists() else None

def verify(name: str, version: str) -> bool:
    """저장할 때 적어 둔 지문과 지금 파일의 지문을 비교한다."""
    now = file_hash(version_dir(name, version) / MODEL_FILE)
    return now == read_meta(name, version)["sha256"]
