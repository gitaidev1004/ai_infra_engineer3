"""출력 길이를 바꿔 가며 TTFT와 TPS가 어떻게 달라지는지 보는 실험."""
import sys
from bench_llm import run
def main():
    times = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"{'출력길이':>8}{'TTFT평균':>12}{'TPS평균':>11}{'전체시간':>12}")
    for n in [32, 64, 128, 256, 512]:
        s = run(times=times, max_tokens=n)
        if not s["ok"]:
            continue
        total = s["ttft_ms_avg"] / 1000 + n / s["tps_avg"]
        print(f"{n:>8}{s['ttft_ms_avg']:>11.1f}ms"
              f"{s['tps_avg']:>11.2f}{total:>11.2f}초")
    return 0
if __name__ == "__main__":
    sys.exit(main())
