"""nvidia-smi를 호출해 GPU 상태를 읽어 오는 프로그램.

GPU가 없는 컴퓨터에서도 오류 없이 안내 문구를 출력하도록 만들었다.
"""
import shutil
import subprocess

# 뽑아 올 항목 목록. nvidia-smi가 요구하는 이름 그대로 적는다.
FIELDS = [
    "index",             # GPU 번호
    "name",              # 제품 이름
    "temperature.gpu",   # 온도(섭씨)
    "utilization.gpu",   # 사용률(%)
    "memory.used",       # 사용 중인 VRAM(MiB)
    "memory.total",      # 전체 VRAM(MiB)
]


def has_nvidia_smi() -> bool:
    """nvidia-smi 명령을 쓸 수 있는지 확인한다."""
    return shutil.which("nvidia-smi") is not None


def read_gpu_status() -> list[dict]:
    """nvidia-smi를 실행해 GPU별 상태를 사전 목록으로 돌려준다."""
    command = [
        "nvidia-smi",
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True)

    rows = []
    for line in result.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        rows.append(dict(zip(FIELDS, values)))
    return rows


def main() -> None:
    """GPU 상태를 사람이 읽기 좋은 형태로 출력한다."""
    if not has_nvidia_smi():
        print("NVIDIA GPU 또는 드라이버를 찾을 수 없습니다.")
        print("1.3절 (5)-⑤의 대안을 참고하세요.")
        return

    for gpu in read_gpu_status():
        used = int(gpu["memory.used"])
        total = int(gpu["memory.total"])
        ratio = used / total * 100

        print(f'[GPU {gpu["index"]}] {gpu["name"]}')
        print(f'  온도      : {gpu["temperature.gpu"]} C')
        print(f'  사용률    : {gpu["utilization.gpu"]} %')
        print(f'  메모리    : {used} / {total} MiB ({ratio:.1f} %)')


if __name__ == "__main__":
    main()
