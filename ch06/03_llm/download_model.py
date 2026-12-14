"""Hugging Face에서 LLM 가중치를 내려받아 정해진 폴더에 두는 프로그램."""
import os, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(Path.home() / "models")))
ALLOW = ["*.safetensors", "*.json", "*.txt", "*.model"]
def free_gb(path):   # 그 디스크의 남은 공간을 GB로 돌려준다
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1024 ** 3
def download(model_id=MODEL_ID, target=MODEL_DIR, need_gb=10):
    """모델 한 벌을 받는다. 이미 있으면 빠진 것만 받는다."""
    if free_gb(target) < need_gb:
        raise RuntimeError(f"디스크 여유가 {need_gb}GB보다 적다.")
    return Path(snapshot_download(repo_id=model_id, allow_patterns=ALLOW,
                                  local_dir=str(target / model_id.split("/")[-1]),
                                  max_workers=4))
def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else MODEL_ID
    print(f"내려받을 모델 : {model_id}")
    print(f"저장 위치 : {MODEL_DIR}  (여유 {free_gb(MODEL_DIR):.1f} GB)")
    path = download(model_id)
    files = sorted(p for p in path.rglob("*") if p.is_file())
    for f in files[:5]:
        print(f"  {f.name:<30}{f.stat().st_size / 1024 ** 2:>9.1f} MB")
    total = sum(f.stat().st_size for f in files) / 1024 ** 3
    print(f"파일 {len(files)}개, 전체 {total:.2f} GB / 경로 {path}")
    return 0
sys.exit(main()) if __name__ == "__main__" else None
