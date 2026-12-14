"""정적 배치와 연속 배치를 같은 조건으로 돌려 보고 결과를 비교한다."""
import unicodedata

SLOTS = 4                       # 동시에 처리할 수 있는 자리 수
# (요청 이름, 도착 시각, 만들어야 할 토큰 수)
JOBS = [("A", 0, 9), ("B", 0, 4), ("C", 0, 6), ("D", 0, 3),
        ("E", 1, 6), ("F", 2, 5), ("G", 3, 5), ("H", 4, 3),
        ("I", 5, 2), ("J", 6, 4)]
STEPS = 22                      # 몇 단계까지 돌려 볼까


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def run(mode):
    """mode가 'static'이면 묶음 단위로, 'continuous'면 자리 단위로 처리한다."""
    waiting = [list(j) for j in JOBS]       # 아직 시작하지 않은 요청
    slots = [None] * SLOTS                  # 각 자리에 올라간 요청
    done, timeline = [], []

    for step in range(STEPS):
        # ① 자리를 채운다
        if mode == "static":
            empty = all(s is None for s in slots)   # 묶음이 통째로 끝나야 한다
        else:
            empty = True                            # 빈 자리는 언제든 채운다
        if empty:
            for i in range(SLOTS):
                if slots[i] is None:
                    ready = [w for w in waiting if w[1] <= step]
                    if ready:
                        slots[i] = ready[0]
                        waiting.remove(ready[0])
                        slots[i].append(step)       # 시작 시각을 적어 둔다

        timeline.append([s[0] if s else "·" for s in slots])

        # ② 한 단계 동안 토큰을 하나씩 만든다
        for i, s in enumerate(slots):
            if s is None:
                continue
            s[2] -= 1
            if s[2] == 0:
                done.append((s[0], s[3], step + 1))  # 이름, 시작, 끝
                slots[i] = None
    return done, timeline


print(f"자리 {SLOTS}개 · 요청 {len(JOBS)}건 · {STEPS}단계까지\n")
for mode, title in (("static", "정적 배치"), ("continuous", "연속 배치")):
    done, timeline = run(mode)
    print(f"[{title}]")
    for i in range(SLOTS):
        row = " ".join(timeline[t][i] for t in range(STEPS))
        print(f"  자리{i + 1} | {row}")
    waits = [start - dict((j[0], j[1]) for j in JOBS)[name]
             for name, start, _e in done]
    last = max(e for _n, _s, e in done)
    print(f"  모두 끝난 단계 {last} · 평균 대기 {sum(waits) / len(waits):.1f}단계 "
          f"· 최대 대기 {max(waits)}단계")
    print(f"  단계당 처리량 {sum(j[2] for j in JOBS) / last:.2f} 토큰/단계\n")
