"""연속으로 예약하는 방식과 블록으로 나눠 주는 방식의 낭비를 비교한다."""
import unicodedata

BLOCK = 16              # 블록 한 개에 담는 토큰 수
TOTAL_BLOCKS = 96       # GPU에 만들어 둔 전체 블록 수
MAX_LEN = 512           # 요청 하나가 쓸 수 있는 최대 토큰 수
# (요청 이름, 실제로 쓴 토큰 수)
REQUESTS = [("A", 180), ("B", 420), ("C", 95), ("D", 260), ("E", 48)]


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def blocks_for(tokens):
    """토큰 수를 담으려면 블록이 몇 개 필요한지 올림으로 센다."""
    return -(-tokens // BLOCK)          # 올림 나눗셈


print(f"블록 {BLOCK}토큰 · 전체 {TOTAL_BLOCKS}블록"
      f"({TOTAL_BLOCKS * BLOCK}토큰) · 최대 길이 {MAX_LEN}토큰\n")

print(pad("요청", 8) + "쓴 토큰   예전 방식(예약)   새 방식(블록)   아낀 블록")
print("-" * 64)
old_total = new_total = 0
for name, used in REQUESTS:
    old = blocks_for(MAX_LEN)           # 최대 길이만큼 통째로 잡는다
    new = blocks_for(used)              # 쓴 만큼만 받아 간다
    old_total += old
    new_total += new
    print(pad("  " + name, 8)
          + f"{used:7d}{old:14d}블록{new:13d}블록{old - new:9d}블록")

print("-" * 64)
print(pad("  합계", 8) + f"{sum(u for _n, u in REQUESTS):7d}"
      f"{old_total:14d}블록{new_total:13d}블록"
      f"{old_total - new_total:9d}블록")

print(f"\n예전 방식: {old_total}블록이 필요한데 "
      f"전체는 {TOTAL_BLOCKS}블록뿐이다.")
if old_total > TOTAL_BLOCKS:
    fit, acc = 0, 0
    for _n, _u in REQUESTS:
        if acc + blocks_for(MAX_LEN) > TOTAL_BLOCKS:
            break
        acc += blocks_for(MAX_LEN)
        fit += 1
    print(f"  → 앞의 {fit}건만 받고 나머지는 거절된다.")
print(f"새 방식: {new_total}블록만 쓰므로 "
      f"{TOTAL_BLOCKS - new_total}블록이 그대로 남는다.")
print(f"  → 남은 블록으로 {(TOTAL_BLOCKS - new_total) * BLOCK}토큰을 "
      f"더 받을 수 있다.")
waste = (old_total - new_total) / old_total * 100
print(f"\n예전 방식이 잡아 두고도 쓰지 않던 자리는 전체의 {waste:.0f}%였다.")
