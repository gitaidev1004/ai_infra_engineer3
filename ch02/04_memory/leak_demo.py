"""결과를 GPU에 쌓는 코드와 CPU로 내리는 코드의 차이를 보는 프로그램."""
import torch
from torch import nn

from mem_report import pick_device, report, reset_peak, free_cache

ROUNDS, BATCH, FEATURES = 50, 64, 2048

def collect(model, device: torch.device, to_cpu: bool) -> int:
    """to_cpu가 True면 결과를 CPU로 내려 담는다."""
    collected = []
    with torch.inference_mode():
        for _ in range(ROUNDS):
            x = torch.randn(BATCH, FEATURES, device=device)
            out = model(x)
            collected.append(out.cpu() if to_cpu else out)
    return len(collected)

def main() -> None:
    device = pick_device()
    model = nn.Sequential(nn.Linear(FEATURES, FEATURES), nn.ReLU(),
                          nn.Linear(FEATURES, FEATURES)).to(device).eval()
    print(f"디바이스 {device} / {ROUNDS}회 반복")
    report("모델만 올린 상태")

    reset_peak()
    report(f"나쁜 예 ({collect(model, device, False)}건 보관)")

    free_cache()        # 공정한 비교를 위해 앞 실험 흔적을 지운다
    reset_peak()
    report(f"좋은 예 ({collect(model, device, True)}건 보관)")

if __name__ == "__main__":
    main()
