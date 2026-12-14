"""서빙 환경이 제대로 살아 있는지 한 번에 점검하는 운영 스크립트."""
import json, shutil, subprocess, sys, time
import urllib.error, urllib.request
SERVICES = [("이미지 추론 API", "http://127.0.0.1:8100/healthz"),
            ("LLM 게이트웨이", "http://127.0.0.1:8200/healthz"),
            ("vLLM 추론 서버", "http://127.0.0.1:8000/health")]
RESULTS = []
def add(name, ok, detail):
    RESULTS.append({"name": name, "ok": ok, "detail": detail})
def http_check(name, url, timeout=3.0):   # 창구 하나를 불러 확인한다
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as res:
            body = res.read(200).decode("utf-8", "replace").strip()
            took = (time.perf_counter() - started) * 1000
            add(name, res.status == 200, f"{res.status} {took:.0f}ms {body[:48]}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        add(name, False, f"연결 실패 — {exc}")
def gpu_check():   # GPU 메모리와 온도가 위험 수준인지 본다
    if shutil.which("nvidia-smi") is None:
        add("GPU 상태", True, "GPU 없음 — CPU 환경으로 본다")
        return
    query = "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu"
    try:
        out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        util, used, total, temp = out.stdout.strip().splitlines()[0].split(",")
    except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
        add("GPU 상태", False, "nvidia-smi 읽기 실패")
        return
    pct = float(used) / max(float(total), 1.0) * 100
    add("GPU 상태", pct < 95 and float(temp) < 85,
        f"사용률 {util.strip()}% 메모리 {pct:.1f}% 온도 {temp.strip()}C")
def main():
    for name, url in SERVICES:
        http_check(name, url)
    gpu_check()
    add("디스크 여유", shutil.disk_usage("/").free / 1024 ** 3 >= 10.0,
        f"{shutil.disk_usage('/').free / 1024 ** 3:.1f} GB")
    print("=== AI 서빙 운영 점검 ===")
    for r in RESULTS:
        print(f" [{'정상' if r['ok'] else '이상'}] {r['name']:<16}{r['detail']}")
    bad = [r["name"] for r in RESULTS if not r["ok"]]
    print(f" 전체 {len(RESULTS)}개 중 정상 {len(RESULTS) - len(bad)}개")
    if bad:
        print(" 조치가 필요한 항목:", ", ".join(bad))
    with open("ops_check_last.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=2)
    return 1 if bad else 0
sys.exit(main()) if __name__ == "__main__" else None
