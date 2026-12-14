"""성능 개선 전과 후를 같은 조건으로 측정해 표로 비교한다."""
import argparse
import asyncio
import json
import unicodedata
from pathlib import Path

from loadtest import run_phase

REQUESTS, CONCURRENCY, MAX_TOKENS = 40, 8, 64

# (화면에 쓸 이름, 딕셔너리 키, 단위, 작을수록 좋은가)
METRICS = [("전체 소요", "wall", "s", True),
           ("TTFT 평균", "ttft_avg", "ms", True),
           ("TTFT p95", "ttft_p95", "ms", True),
           ("응답 p95", "lat_p95", "s", True),
           ("처리량", "rps", "req/s", False),
           ("토큰 처리량", "tps", "tok/s", False)]


def pad(text: str, width: int) -> str:
    """한글은 두 칸을 차지하므로, 실제 폭을 세어 빈칸을 채운다."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1
            for ch in text)
    return text + " " * max(0, width - w)


def measure(out: Path) -> None:
    """지금 떠 있는 서버를 측정해 결과를 파일로 저장한다."""
    r = asyncio.run(run_phase(REQUESTS, CONCURRENCY, MAX_TOKENS))
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"측정 완료 → {out}  "
          f"(RPS {r['rps']:.2f}, p95 {r['lat_p95']:.2f}s)")


def show(before: Path, after: Path) -> None:
    """저장된 두 결과를 나란히 놓고 변화율을 계산한다."""
    b = json.loads(before.read_text(encoding="utf-8"))
    a = json.loads(after.read_text(encoding="utf-8"))
    print(f"조건: 요청 {REQUESTS}건 / 동시 {CONCURRENCY} / "
          f"토큰 {MAX_TOKENS}개\n")
    print(pad("지표", 16) + pad("단위", 8) + "   개선 전     개선 후    변화")
    print("-" * 56)
    for name, key, unit, lower_is_better in METRICS:
        x, y = b[key], a[key]
        rate = (y - x) / x * 100
        mark = "좋아짐" if (rate < 0) == lower_is_better else "나빠짐"
        print(pad(name, 16) + pad(unit, 8)
              + f"{x:>9.2f}{y:>11.2f}  {rate:>+7.1f}% {mark}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")             # 측정해서 파일로 저장
    ap.add_argument("--show", nargs=2)    # 두 파일을 비교
    a = ap.parse_args()
    if a.save:
        measure(Path(a.save))
    else:
        show(Path(a.show[0]), Path(a.show[1]))
