"""nvidia-smi를 주기적으로 실행해 GPU 상태를 CSV로 쌓는다."""
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

OUT = Path("ch05/logs/gpu.csv")
SECONDS = int(sys.argv[1]) if len(sys.argv) > 1 else 60   # 몇 초 동안 모을까

# nvidia-smi에서 받아 올 항목. 순서가 아래 FIELDS와 1:1로 맞아야 한다.
QUERY = ("utilization.gpu,memory.used,memory.total,"
         "temperature.gpu,power.draw")
FIELDS = ["time", "util", "mem_used", "mem_total", "temp", "power"]


def read_gpu() -> list[str] | None:
    """nvidia-smi를 한 번 실행해 값 목록을 돌려준다."""
    cmd = ["nvidia-smi", f"--query-gpu={QUERY}",
           "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=5, check=True).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return None                      # GPU가 없거나 명령이 실패했다
    first = out.strip().splitlines()[0]  # GPU가 여러 장이면 첫 줄만 쓴다
    return [v.strip() for v in first.split(",")]


OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(FIELDS)

    for i in range(SECONDS):
        values = read_gpu()
        if values is None:
            print("nvidia-smi를 실행할 수 없다. GPU와 드라이버를 확인한다.")
            break
        row = [datetime.now().strftime("%H:%M:%S")] + values
        writer.writerow(row)
        f.flush()                        # 중간에 멈춰도 내용이 남도록 한다
        print(f"[{row[0]}] 사용률 {row[1]:>3}%  "
              f"메모리 {row[2]:>6}/{row[3]}MiB  "
              f"{row[4]}C  {row[5]}W", end="\r")
        time.sleep(1)

print(f"\n{SECONDS}초 동안 모은 결과를 {OUT}에 저장했다.")
