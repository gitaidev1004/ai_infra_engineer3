"""LLM 서버의 TTFT와 TPS를 재는 측정 프로그램."""
import json, os, statistics, sys, time
import urllib.error, urllib.request
BASE = os.environ.get("LLM_BASE", "http://127.0.0.1:8200")
MODEL = os.environ.get("MODEL_NAME", "Qwen2.5-1.5B-Instruct")
PROMPT = "GPU 서빙 인프라를 운영할 때 주의할 점을 자세히 설명해라."
def measure_once(prompt=PROMPT, max_tokens=128):   # 요청 한 건을 잰다
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "stream": True,
                       "messages": [{"role": "user", "content": prompt}]
                       }).encode("utf-8")
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    started, first_at, pieces = time.perf_counter(), None, 0
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            for raw in res:                      # 도착한 줄부터 바로 읽는다
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                first_at = first_at or time.perf_counter()   # 첫 조각 = TTFT
                pieces += 1
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"ok": False, "error": str(exc)}
    if not pieces:
        return {"ok": False, "error": "조각을 하나도 받지 못했다"}
    gen = max(time.perf_counter() - first_at, 1e-6)
    return {"ok": True, "ttft_ms": round((first_at - started) * 1000, 1),
            "tokens": pieces, "tps": round(pieces / gen, 2)}
def percentile(values, pct):   # 정렬한 값에서 백분위 수를 고른다
    o = sorted(values)
    return o[min(len(o) - 1, max(0, round(pct / 100 * len(o)) - 1))]
def run(times=10, max_tokens=128):   # 여러 번 보내 통계를 낸다
    rows = [measure_once(max_tokens=max_tokens) for _ in range(times)]
    for i, r in enumerate(rows, 1):
        print(f"  [{i:2d}/{times}] " + (f"TTFT {r['ttft_ms']:7.1f} ms  조각 "
              f"{r['tokens']:4d}  TPS {r['tps']:6.2f}"
              if r["ok"] else "실패 " + r["error"]))
    good = [r for r in rows if r["ok"]]
    t = [r["ttft_ms"] for r in good]
    return {"ok": bool(good), "samples": len(good),
            "failed": len(rows) - len(good),
            "ttft_ms_avg": round(statistics.mean(t), 1) if t else 0,
            "ttft_ms_p95": round(percentile(t, 95), 1) if t else 0,
            "tps_avg": round(statistics.mean(r["tps"] for r in good), 2) if good else 0}
def main():
    s = run(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
    if not s["ok"]:
        print("모든 요청이 실패했다. 서버가 떠 있는지 확인한다.")
        return 1
    print(f" 성공 {s['samples']}건 / 실패 {s['failed']}건  TTFT 평균 "
          f"{s['ttft_ms_avg']} ms  p95 {s['ttft_ms_p95']} ms  TPS {s['tps_avg']}")
    Path = __import__("pathlib").Path
    Path("result_single.json").write_text(json.dumps(s, ensure_ascii=False),
                                          encoding="utf-8")
    return 0
sys.exit(main()) if __name__ == "__main__" else None
