"""YOLO 검출 모델을 올려 두고 사진에서 물체를 찾아 주는 모듈."""
import time
import numpy as np
from ultralytics import YOLO
from cnn_model import pick_device
class YoloDetector:   # 검출 모델 한 벌을 올려 두고 돌려 쓰는 그릇
    def __init__(self, weight="yolov8n.pt", device=None):
        self.device = device or pick_device()
        self.model = YOLO(weight)
        self.model.to(self.device)
        self.names = self.model.names
        blank = np.zeros((640, 640, 3), dtype="uint8")       # 준비 운동
        self.model.predict(blank, verbose=False, device=self.device)
    def detect(self, image, conf=0.25, max_items=20):   # 상자 목록을 돌려준다
        started = time.perf_counter()
        result = self.model.predict(image, conf=conf, verbose=False,
                                    device=self.device)[0]
        boxes = [{"label": self.names[int(b.cls[0])],
                  "conf": round(float(b.conf[0]), 4),
                  "box": [round(float(v), 1) for v in b.xyxy[0]]}
                 for b in result.boxes]
        boxes.sort(key=lambda d: d["conf"], reverse=True)
        return {"model": "yolov8n", "device": self.device,
                "count": len(boxes), "objects": boxes[:max_items],
                "infer_ms": round((time.perf_counter() - started) * 1000, 2)}
if __name__ == "__main__":
    from PIL import Image
    out = YoloDetector().detect(Image.open("sample.jpg"))
    print("장치 :", out["device"], "/ 찾은 물체 :", out["count"], "개")
    for o in out["objects"][:5]:
        print(f"  {o['label']:<10} {o['conf']:.2f}  {o['box']}")
