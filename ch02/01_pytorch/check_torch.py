"""PyTorch 설치 상태와 GPU 사용 가능 여부를 보여 주는 프로그램."""
import sys

import torch

def main() -> None:
    print("파이썬 버전      :", sys.version.split()[0])
    print("PyTorch 버전     :", torch.__version__)
    print("빌드된 CUDA 버전 :", torch.version.cuda)

    usable = torch.cuda.is_available()
    print("GPU 사용 가능    :", usable)

    if usable:
        # GPU가 있을 때만 아래 정보를 읽을 수 있다.
        print("GPU 이름         :", torch.cuda.get_device_name(0))
    else:
        print("GPU를 찾지 못했다. 모든 연산은 CPU에서 수행된다.")

if __name__ == "__main__":
    main()
