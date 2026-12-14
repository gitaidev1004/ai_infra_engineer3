"""사진을 분류해 상위 후보를 돌려주는 완성형 추론 프로그램."""
import time

import torch
from PIL import Image

from load_cnn import load_classifier, pick_device
from preprocess import SAMPLE

TOP_K, BATCH_SIZE = 5, 8

def load_batch(paths, preprocess, device: torch.device) -> torch.Tensor:
    """여러 사진을 읽어 전처리하고 한 덩어리로 묶는다."""
    tensors = []
    for path in paths:
        img = Image.open(path).convert("RGB")   # 흑백 사진도 3채널로
        tensors.append(preprocess(img))
    # 목록을 쌓아 (장수, 3, 224, 224) 모양으로 만든다.
    return torch.stack(tensors).to(device, non_blocking=True)

def classify(model, batch: torch.Tensor, categories) -> list[list[dict]]:
    """배치를 추론하고 사진마다 상위 후보 목록을 돌려준다."""
    with torch.inference_mode():
        probs = torch.softmax(model(batch), dim=-1)
    scores, indices = torch.topk(probs, k=TOP_K, dim=-1)
    scores, indices = scores.cpu().tolist(), indices.cpu().tolist()
    return [[{"label": categories[i], "score": round(s, 4)}
             for s, i in zip(srow, irow)]
            for srow, irow in zip(scores, indices)]

def main() -> None:
    device = pick_device()
    model, preprocess, categories = load_classifier(device)

    t0 = time.perf_counter()
    batch = load_batch([SAMPLE] * BATCH_SIZE, preprocess, device)
    t1 = time.perf_counter()
    answers = classify(model, batch, categories)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    print(f"배치 {tuple(batch.shape)} / 디바이스 {device}")
    print(f"전처리 {(t1 - t0) * 1000:7.1f} ms   추론 {(t2 - t1) * 1000:7.1f} ms")
    for item in answers[0]:
        print(f"  {item['label'][:22]:<24}{item['score']:.4f}")

if __name__ == "__main__":
    main()
