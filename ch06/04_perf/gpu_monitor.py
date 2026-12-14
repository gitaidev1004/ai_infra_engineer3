"""GPU 자원을 일정 간격으로 기록해 CSV로 남기는 감시 프로그램."""
import csv, shutil, subprocess, sys, time
from datetime import datetime
from pathlib import Path
FIELDS = ["utilization.gpu", "memory.used", "memory.total",
          "temperature.gpu", "power.draw"]
HEADER = ["time", "util_pct", "mem_pct", "temp_c", "power_w"]
def sample():   # 지금 이 순간의 GPU 숫자를 한 줄로 읽어 온다
    if shutil.which("nvidia-smi") is None:
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10)
    util, used, total, temp, power = (
        float(p) for p in out.stdout.strip().splitlines()[0].split(","))
    return [datetime.now().isoformat(timespec="seconds"), util,
            round(used / max(total, 1.0) * 100, 1), temp, power]
def monitor(seconds=30, interval=1.0):   # 모아서 CSV로 저장한다
    Path("logs").mkdir(parents=True, exist_ok=True)
    path = Path("logs") / f"gpu_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rows, deadline = [], time.monotonic() + seconds
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        while time.monotonic() < deadline:
            row = sample()
            if row is None:
                print("GPU를 찾지 못했다. CPU 환경에서는 건너뛴다.")
                break
            writer.writerow(row); rows.append(row); f.flush()
            print(f"  {row[0]}  사용률 {row[1]:5.1f}%"
                  f"  메모리 {row[2]:5.1f}%  온도 {row[3]:4.0f}C")
            time.sleep(interval)
    return path, rows
def main():
    seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(f"{seconds}초 동안 1초 간격으로 GPU를 기록한다. (Ctrl+C로 중단)")
    path, rows = monitor(seconds)
    if not rows:
        return 1
    util = [r[1] for r in rows]
    print(f" 표본 {len(rows)}개  저장 {path}  사용률 평균 "
          f"{sum(util) / len(util):.1f}%  최대 {max(util):.1f}%")
    return 0
sys.exit(main()) if __name__ == "__main__" else None
