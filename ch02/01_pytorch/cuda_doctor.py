"""GPU를 쓸 수 없는 원인을 단계별로 찾아 주는 진단 프로그램."""
import shutil

import torch

def check_driver() -> tuple[bool, str]:
    """nvidia-smi 명령이 설치되어 있는지 확인한다."""
    if shutil.which("nvidia-smi") is None:
        return False, "nvidia-smi 가 없다. 그래픽 드라이버를 설치한다."
    return True, "드라이버 정상"

def check_build() -> tuple[bool, str]:
    """CUDA 지원 PyTorch가 설치되었는지 확인한다."""
    if torch.version.cuda is None:
        return False, "CPU 전용 PyTorch다. cu124 주소로 다시 설치한다."
    return True, f"CUDA {torch.version.cuda}용으로 빌드됨"

def check_runtime() -> tuple[bool, str]:
    """실제로 GPU 연산이 되는지 아주 작은 계산으로 시험한다."""
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() 이 False 다."
    value = (torch.ones(4, device="cuda:0") * 2).sum().item()
    return True, f"GPU 연산 성공 (검산값 {value:.0f}, 기대값 8)"

def main() -> None:
    for name, func in [("① 드라이버", check_driver),
                       ("② PyTorch 빌드", check_build),
                       ("③ 실제 연산", check_runtime)]:
        ok, message = func()
        print(f"[{'통과' if ok else '실패'}] {name} — {message}")
        if not ok:
            print("여기서 막혔다. 해결 전까지 모든 예제는 CPU로 동작한다.")
            return
    print("모든 점검을 통과했다. GPU로 추론할 수 있다.")

if __name__ == "__main__":
    main()
