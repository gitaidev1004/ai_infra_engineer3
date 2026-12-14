"""모델을 올려 질문에 답하게 하는 가장 기본적인 예제."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    # GPU가 있으면 GPU를, 없으면 CPU를 쓴다.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("사용 장치 :", device)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,   # 가중치를 BF16으로 올린다
        device_map=device,            # 어느 장치에 올릴지 지정
    )

    # 대화형 모델은 정해진 서식에 맞춰 질문을 넣어야 한다.
    messages = [{"role": "user", "content": "GPU가 무엇인지 두 문장으로 설명해 줘."}]
    prompt = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

    inputs = tok(prompt, return_tensors="pt").to(device)
    print("입력 토큰 수 :", inputs["input_ids"].shape[1])

    output = model.generate(**inputs, max_new_tokens=120, do_sample=False)

    answer = tok.decode(output[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True)
    print("-" * 56)
    print(answer)


if __name__ == "__main__":
    main()
