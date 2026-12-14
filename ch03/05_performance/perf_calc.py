"""TTFT, TPOT, TPS를 서로 바꿔 계산하는 성능 계산기."""


def latency(ttft: float, tpot: float, out_tokens: int) -> float:
    """응답 하나가 끝날 때까지 걸리는 전체 시간(초)."""
    return ttft + tpot * (out_tokens - 1)


def user_tps(tpot: float) -> float:
    """사용자 한 명이 체감하는 초당 토큰 수."""
    return 1.0 / tpot


def server_tps(tpot: float, batch: int) -> float:
    """서버 전체가 1초에 뽑아내는 토큰 수."""
    return batch / tpot


def capacity(tpot: float, batch: int, out_tokens: int) -> float:
    """1분 동안 처리할 수 있는 요청 건수."""
    return 60.0 / (tpot * out_tokens) * batch


def main() -> None:
    ttft = 0.42          # 첫 토큰까지 0.42초
    tpot = 0.025         # 토큰 하나에 25밀리초
    out = 300            # 답 길이 300토큰

    print("입력 조건")
    print(f"  TTFT       : {ttft:.3f} 초")
    print(f"  TPOT       : {tpot:.3f} 초 ({tpot * 1000:.0f} ms)")
    print(f"  출력 길이  : {out} 토큰")
    print()
    print("계산 결과")
    print(f"  응답 완료까지      : {latency(ttft, tpot, out):7.2f} 초")
    print(f"  사용자 체감 속도   : {user_tps(tpot):7.1f} 토큰/초")
    print()
    print(f"{'동시요청':>8} {'서버 TPS':>10} {'분당 처리':>10}")
    print("-" * 32)
    for batch in (1, 4, 8, 16, 32):
        print(f"{batch:>8} {server_tps(tpot, batch):>10.0f} "
              f"{capacity(tpot, batch, out):>10.1f}")


if __name__ == "__main__":
    main()
