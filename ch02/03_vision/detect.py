"""물체를 찾아 겹친 상자를 정리하고 결과를 JSON으로 돌려주는 프로그램."""
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from load_cnn import pick_device
from load_detector import load_detector

SRC, OUT_JSON, IOU_MAX = Path("sample.jpg"), Path("detected.json"), 0.5

def iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """상자 a 하나와 상자 b 여러 개의 겹침 비율을 구한다."""
    left = torch.maximum(a[0], b[:, 0])      # 더 오른쪽 경계를 고른다
    top = torch.maximum(a[1], b[:, 1])
    right = torch.minimum(a[2], b[:, 2])     # 더 왼쪽 경계를 고른다
    bottom = torch.minimum(a[3], b[:, 3])
    # 음수가 나오면 겹치지 않는다는 뜻이므로 0으로 눌러 준다.
    inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a + area_b - inter          # 겹친 부분은 한 번만 센다
    return inter / union.clamp(min=1e-9)     # 0으로 나누기 방지

def nms(boxes: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """겹치는 상자를 정리하고 남길 상자의 번호를 돌려준다."""
    order = scores.argsort(descending=True)  # 점수 높은 순서
    keep = []
    while order.numel() > 0:
        best = order[0]
        keep.append(best.item())
        rest = order[1:]
        if rest.numel() == 0:
            break
        order = rest[iou(boxes[best], boxes[rest]) <= IOU_MAX]
    return torch.tensor(keep, dtype=torch.long)

def to_records(output: dict, categories, size) -> list[dict]:
    """모델 출력을 JSON으로 보낼 수 있는 목록으로 바꾼다."""
    boxes, scores = output["boxes"].cpu(), output["scores"].cpu()
    labels = output["labels"].cpu()
    if boxes.numel() == 0:          # 아무것도 못 찾은 경우
        return []

    keep = nms(boxes, scores)
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    width, height = size
    records = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (round(float(v), 1) for v in boxes[i])
        records.append({"label": categories[int(labels[i])],
                        "score": round(float(scores[i]), 4),
                        "xyxy": [x1, y1, x2, y2],
                        "xywh": [x1, y1, round(x2 - x1, 1), round(y2 - y1, 1)],
                        "relative": [round(x1 / width, 4),
                                     round(y1 / height, 4)]})
    return records

def main() -> None:
    device = pick_device()
    model, categories = load_detector(device, score_min=0.5)
    image = Image.open(SRC).convert("RGB")
    # 탐지 모델은 0~1 범위 Tensor 목록을 받는다. 크기 조절은 필요 없다.
    with torch.inference_mode():
        output = model([TF.to_tensor(image).to(device)])[0]

    records = to_records(output, categories, image.size)
    print(f"디바이스 {device} / 찾은 물체 {len(records)}개")
    for i, item in enumerate(records, start=1):
        print(f"  [{i}] {item['label']:<12} {item['score']:.2f}  "
              f"xyxy={item['xyxy']}")
    OUT_JSON.write_text(json.dumps(
        {"image": SRC.name, "objects": records},
        ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
