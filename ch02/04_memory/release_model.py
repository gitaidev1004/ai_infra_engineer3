"""모델을 올리고 내리며 GPU 메모리가 회수되는지 확인하는 프로그램."""
import gc

import torch
from torch import nn

from mem_report import pick_device, report, free_cache

FEATURES, HIDDEN = 2048, 4096

def build_model(device: torch.device, depth: int) -> nn.Module:
    """지정한 깊이만큼 층을 쌓은 모델을 만든다."""
    layers: list[nn.Module] = [nn.Linear(FEATURES, HIDDEN), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(HIDDEN, HIDDEN), nn.ReLU()]
    layers.append(nn.Linear(HIDDEN, 10))
    # 별표는 목록을 하나하나의 인자로 풀어 넘기라는 표시다.
    return nn.Sequential(*layers).to(device).eval()

def release(model: nn.Module | None) -> None:
    """모델을 GPU에서 완전히 내린다."""
    if model is None:
        return
    model.to("cpu")      # ① GPU 쪽 가중치를 먼저 풀어 준다
    del model            # ② 파이썬 쪽 참조를 없앤다
    gc.collect()
    free_cache()         # ③ 캐싱 할당자가 쥔 구역을 반납한다

def main() -> None:
    device = pick_device()
    report("① 아무것도 없음")

    small = build_model(device, depth=2)
    report("② 작은 모델 적재")
    big = build_model(device, depth=6)
    report("③ 큰 모델 추가")

    release(small)
    small = None         # 부른 쪽의 이름도 비워야 한다
    report("④ 작은 모델 해제")
    release(big)
    big = None
    report("⑤ 큰 모델 해제")

    current = build_model(device, depth=3)
    report("⑥ 새 모델 적재")
    release(current)
    current = build_model(device, depth=3)
    report("⑦ 같은 크기로 교체")

if __name__ == "__main__":
    main()
