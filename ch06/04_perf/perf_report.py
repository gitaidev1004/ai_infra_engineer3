"""측정 결과 파일을 모아 성능 분석 보고서를 만드는 프로그램."""
import csv, json, sys
from datetime import datetime
from pathlib import Path
TARGET = {"ttft_p95_ms": 1000.0, "tps_avg": 30.0, "gpu_util_pct": 70.0}
def load_json(name):
    p = Path(name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
def latest_gpu_log():   # 가장 최근 GPU 기록에서 평균과 최대를 낸다
    files = sorted(Path("logs").glob("gpu_*.csv"))
    if not files:
        return None
    with files[-1].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))     # 첫 줄을 이름으로 삼는다
    util = [float(r["util_pct"]) for r in rows] or [0.0]
    return {"file": files[-1].name, "samples": len(rows),
            "util_avg": round(sum(util) / len(util), 1)}
def verdict(single, load, gpu):   # 목표와 비교해 판정과 할 일을 적는다
    rows = []
    if single:
        rows.append((f"TTFT p95 {single['ttft_ms_p95']} ms", "1000 ms 이하",
                     single["ttft_ms_p95"] <= TARGET["ttft_p95_ms"],
                     "입력을 줄이거나 동시 요청을 제한한다"))
        rows.append((f"생성 속도 {single['tps_avg']} TPS", "30 TPS 이상",
                     single["tps_avg"] >= TARGET["tps_avg"],
                     "양자화하거나 더 작은 모델로 바꾼다"))
    if gpu:
        rows.append((f"GPU 사용률 평균 {gpu['util_avg']}%", "70% 이상",
                     gpu["util_avg"] >= TARGET["gpu_util_pct"],
                     "배치 크기를 올려 GPU를 더 바쁘게 한다"))
    best = max((r for r in load or [] if r["ok"]),
               key=lambda r: r["total_tps"], default=None)
    if best:
        rows.append((f"포화 동시 요청 {best['concurrency']}개",
                     f"총 {best['total_tps']} TPS", True,
                     f"max-num-seqs 를 {best['concurrency']}로 맞춘다"))
    return rows
def write_report(single, load, gpu, rows):   # 마크다운 보고서를 남긴다
    Path("reports").mkdir(parents=True, exist_ok=True)
    path = Path("reports") / f"perf_{datetime.now():%Y%m%d_%H%M}.md"
    out = [f"# GPU 및 LLM 성능 분석 보고서 ({datetime.now():%Y-%m-%d %H:%M})\n",
           f"\n## 1. 단일 요청\n\n- {single}\n" if single else "",
           f"\n## 3. GPU 자원\n\n- {gpu}\n" if gpu else "",
           "\n## 2. 동시 요청\n\n| 동시 | 성공 | 총 TPS | TTFT p95 |\n|---|---|---|---|\n"]
    out += [f"| {r['concurrency']} | {r['ok']} | {r['total_tps']} |"
            f" {r['ttft_p95_ms']} |\n" for r in load or [] if r["ok"]]
    out.append("\n## 4. 판정과 다음 할 일\n\n| 측정값 | 목표 | 판정 | 손볼 곳 |"
               "\n|---|---|---|---|\n")
    out += [f"| {v} | {t} | {'합격' if ok else '미달'} | {todo} |\n"
            for v, t, ok, todo in rows]
    path.write_text("".join(out), encoding="utf-8")
    return path
def main():
    single, load = load_json("result_single.json"), load_json("result_load.json")
    gpu = latest_gpu_log()
    rows = verdict(single, load, gpu)
    print("=== 성능 분석 보고서 요약 ===")
    for v, t, ok, todo in rows:
        print(f" [{'합격' if ok else '미달'}] {v:<28}{t}")
        if not ok:
            print(f"         → {todo}")
    print(" 보고서 파일 :", write_report(single, load, gpu, rows))
    return 0
sys.exit(main()) if __name__ == "__main__" else None
