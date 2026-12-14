"""ImageNet으로 미리 학습된 CNN 분류 모델을 GPU에 올려 두는 모듈."""
import time
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18
def pick_device():   # GPU가 있으면 GPU를, 없으면 CPU를 고른다
    return "cuda:0" if torch.cuda.is_available() else "cpu"
class CnnClassifier:   # 모델을 한 번만 올려 두고 돌려 쓰는 그릇
    def __init__(self, device=None):
        self.device = device or pick_device()
        self.weights = ResNet18_Weights.IMAGENET1K_V1
        self.labels = list(self.weights.meta["categories"])
        self.model = resnet18(weights=self.weights)
        self.model.eval()              # 시험 보는 상태로 바꾼다
        self.model.to(self.device)
        self.classify(np.zeros((3, 224, 224), dtype=np.float32))   # 준비 운동
    @torch.no_grad()
    def classify(self, arr, topk=5):   # 상위 k개의 이름과 확률을 돌려준다
        started = time.perf_counter()
        x = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
        probs = torch.softmax(self.model(x.to(self.device))[0], dim=0)
        values, indices = torch.topk(probs, topk)
        return {"model": "resnet18", "device": self.device,
                "top": [{"label": self.labels[int(i)], "prob": round(float(v), 4)}
                        for v, i in zip(values, indices)],
                "infer_ms": round((time.perf_counter() - started) * 1000, 2)}
if __name__ == "__main__":
    clf = CnnClassifier()
    print("장치 :", clf.device, "/ 라벨 수 :", len(clf.labels))
    out = clf.classify(np.random.randn(3, 224, 224).astype(np.float32))
    for r in out["top"][:3]:
        print(f"  {r['label']:<24} {r['prob']:.4f}")
    print("추론 시간 :", out["infer_ms"], "ms")
