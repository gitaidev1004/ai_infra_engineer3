"""인터넷 없이 로컬 폴더의 모델만으로 실행한다."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 모델 ID 대신 폴더 경로를 넘긴다.
MODEL_DIR = "D:/models/qwen2.5-0.5b-instruct"


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # local_files_only=True 를 주면 인터넷 접속을 아예 시도하지 않는다.
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map=device,
        local_files_only=True,
    )

    # 이후 사용법은 run_model.py와 완전히 같다.
    print("불러오기 완료 :", MODEL_DIR)


if __name__ == "__main__":
    main()
