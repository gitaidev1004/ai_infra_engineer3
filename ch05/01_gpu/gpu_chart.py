"""수집한 CSV를 읽어 GPU 사용률과 메모리를 글자 막대그래프로 그린다."""
import csv
import statistics
import sys
import unicodedata
from pathlib import Path

CSV_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else "ch05/logs/gpu.csv")
BLOCKS = "·▁▂▃▄▅▆▇█"          # 0~8단계를 나타내는 글자


def pad(text: str, width: int) -> str:
    """한글은 두 칸을 차지하므로 실제 폭을 세어 빈칸을 채운다."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1
            for ch in text)
    return text + " " * max(0, width - w)


def bar(value: float, vmax: float, width: int = 40) -> str:
    """값을 가로 막대로 바꾼다."""
    n = int(round(value / vmax * width))
    return "█" * n + "·" * (width - n)


def spark(values, vmax: float) -> str:
    """값의 흐름을 한 줄짜리 미니 그래프로 바꾼다."""
    return "".join(BLOCKS[min(8, int(v / vmax * 8))] for v in values)


rows = list(csv.DictReader(CSV_PATH.open(encoding="utf-8")))
util = [float(r["util"]) for r in rows]
mem = [float(r["mem_used"]) for r in rows]
temp = [float(r["temp"]) for r in rows]
power = [float(r["power"]) for r in rows]
mem_total = float(rows[0]["mem_total"])

print(f"파일 {CSV_PATH}  표본 {len(rows)}개  "
      f"{rows[0]['time']} ~ {rows[-1]['time']}\n")

# (이름, 값 목록, 막대의 기준이 되는 최대치, 단위)
items = [("GPU 사용률", util, 100.0, "%"),
         ("메모리 사용", mem, mem_total, "MiB"),
         ("온도", temp, 95.0, "C"),
         ("전력", power, 350.0, "W")]

print(pad("항목", 13) + "     평균      최대  단위 최대치 대비 막대")
for name, vs, vmax, unit in items:
    print(pad(name, 13) + f"{statistics.mean(vs):9.1f} {max(vs):9.1f} "
          f"{unit:<4}" + bar(statistics.mean(vs), vmax, 26))

print("\n[시간 흐름]")
for name, vs, vmax, _u in items:
    print("  " + pad(name, 13) + spark(vs, vmax))

busy = sum(1 for v in util if v >= 90) / len(util) * 100
idle = sum(1 for v in util if v < 10) / len(util) * 100
print(f"\n사용률 90% 이상인 시간 {busy:.0f}%, 10% 미만인 시간 {idle:.0f}%")
print(f"메모리는 {mem_total:.0f}MiB 중 최대 {max(mem):.0f}MiB"
      f"({max(mem) / mem_total * 100:.0f}%)까지 올라갔다")
if max(temp) >= 83:
    print("경고: 온도가 83도를 넘겼다. 클럭이 내려갔을 가능성이 있다")
