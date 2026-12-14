"""허브에서 받은 모델을 로컬 폴더에 정리해 저장한다."""
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SAVE_DIR = Path("D:/models/qwen2.5-0.5b-instruct")


def main() -> None:
    print("불러오는 중 :", MODEL_ID)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(SAVE_DIR)
    model.save_pretrained(SAVE_DIR)

    print("저장 위치 :", SAVE_DIR)
    total = 0
    for f in sorted(SAVE_DIR.iterdir()):
        mb = f.stat().st_size / 1024 / 1024
        total += mb
        print(f"  {f.name:<28} {mb:9.2f} MB")
    print(f"  {'합계':<28} {total:9.2f} MB")


if __name__ == "__main__":
    main()
