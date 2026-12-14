"""nvidia-smi의 숫자를 읽어 한 화면짜리 GPU 상태표로 바꾸는 프로그램."""
import shutil, subprocess, sys
from datetime import datetime
FIELDS = ["index", "name", "driver_version", "temperature.gpu",
          "utilization.gpu", "memory.used", "memory.total", "power.draw"]
def read_gpus():   # nvidia-smi를 CSV 모드로 불러 사전 목록으로 바꾼다
    if shutil.which("nvidia-smi") is None:
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=10)
    return [dict(zip(FIELDS, [p.strip() for p in line.split(",")]))
            for line in out.stdout.strip().splitlines()
            if len(line.split(",")) == len(FIELDS)]
def bar(percent, width=18):   # 사용률을 막대 그림으로 바꾼다
    filled = int(round(max(0.0, min(100.0, percent)) / 100 * width))
    return "#" * filled + "." * (width - filled)
def judge(util, mem_pct, temp):   # 세 숫자를 보고 한 줄 평을 만든다
    if mem_pct >= 95:
        return "위험 — 메모리가 거의 찼다"
    if temp >= 85:
        return "주의 — 온도가 높아 속도가 깎인다"
    if util < 10 and mem_pct > 50:
        return "주의 — 모델만 올라가고 일이 없다"
    return "정상 — 계산이 꽉 돌고 있다" if util >= 80 else "정상 — 여유가 있다"
def main():
    gpus = read_gpus()
    print(f"=== GPU 상태 보고  {datetime.now():%Y-%m-%d %H:%M:%S} ===")
    if not gpus:
        print(" GPU를 찾지 못했다. CPU 모드로 실습을 이어 간다.")
        return 1
    for g in gpus:
        used, total = float(g["memory.used"]), float(g["memory.total"])
        mem, util = used / total * 100, float(g["utilization.gpu"])
        temp = float(g["temperature.gpu"])
        print(f" [{g['index']}] {g['name']}  드라이버 {g['driver_version']}")
        print(f"     사용률 {util:5.1f}% [{bar(util)}]  온도 {temp:4.0f}C"
              f"  전력 {float(g['power.draw']):5.1f}W")
        print(f"     메모리 {mem:5.1f}% [{bar(mem)}]  {used:.0f}/{total:.0f} MiB"
              f"  판정 {judge(util, mem, temp)}")
    return 0
sys.exit(main()) if __name__ == "__main__" else None
