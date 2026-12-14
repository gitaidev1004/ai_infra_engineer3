"""센서 값을 받아 설비 상태를 예측하고 결과를 JSON으로 돌려주는 프로그램."""
import json

import torch

from loader import load_checkpoint
from model_def import INPUT_SIZE

TOP_K = 3

def postprocess(logits: torch.Tensor, names: list[str]) -> list[dict]:
    """모델 출력을 건별 결과 목록으로 바꾼다."""
    probs = torch.softmax(logits, dim=-1)      # 건마다 합이 1이 된다
    k = min(TOP_K, probs.shape[-1])            # 분류 수보다 크면 안 된다
    top_probs, top_idx = torch.topk(probs, k=k, dim=-1)

    # GPU에 있을 수 있으므로 CPU로 내린 뒤 파이썬 값으로 바꾼다.
    top_probs, top_idx = top_probs.cpu().tolist(), top_idx.cpu().tolist()

    results = []
    for prow, irow in zip(top_probs, top_idx):
        candidates = [{"label": names[i], "score": round(p, 4)}
                      for p, i in zip(prow, irow)]
        results.append({"prediction": candidates[0]["label"],
                        "confidence": candidates[0]["score"],
                        "candidates": candidates})
    return results

def main() -> None:
    model, names, device = load_checkpoint("models/ckpt.pth")
    print(f"디바이스 {device} / 라벨 {names}")

    torch.manual_seed(11)
    batch = torch.randn(3, INPUT_SIZE, device=device)
    with torch.inference_mode():
        logits = model(batch)
    print(f"모델 출력 모양 : {tuple(logits.shape)}")

    for i, item in enumerate(postprocess(logits, names), start=1):
        print(f"[{i}번 설비] {item['prediction']} "
              f"(확신도 {item['confidence']:.1%})")
        print("   ", json.dumps(item["candidates"], ensure_ascii=False))

if __name__ == "__main__":
    main()
