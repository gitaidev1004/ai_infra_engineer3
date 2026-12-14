"""토큰 버킷 방식의 호출 횟수 제한기."""
import time
from dataclasses import dataclass, field

@dataclass
class Bucket:

    capacity: float                      # 바구니 최대 용량
    refill_per_sec: float                # 1초에 채워지는 개수
    tokens: float = 0.0                  # 지금 들어 있는 개수
    updated: float = field(default_factory=time.monotonic)

    def take(self, cost: float = 1.0) -> tuple[bool, float]:
        now = time.monotonic()

        # ① 마지막 호출 이후 흐른 시간만큼 한꺼번에 채운다
        gain = (now - self.updated) * self.refill_per_sec
        self.tokens = min(self.capacity, self.tokens + gain)
        self.updated = now

        # ② 꺼낼 수 있으면 꺼내고 통과시킨다
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0

        # ③ 모자라면 얼마나 기다려야 하는지 알려 준다
        return False, round((cost - self.tokens) / self.refill_per_sec, 2)

# 등급별 정책. 돈을 내는 사용자에게 더 큰 바구니를 준다.
POLICY = {"free": {"capacity": 5, "refill_per_sec": 1.0},
          "pro": {"capacity": 30, "refill_per_sec": 10.0}}

BUCKETS: dict[str, Bucket] = {}

def check(owner: str, tier: str, cost: float = 1.0) -> tuple[bool, float]:
    bucket = BUCKETS.get(owner)
    if bucket is None:
        rule = POLICY.get(tier, POLICY["free"])
        bucket = Bucket(rule["capacity"], rule["refill_per_sec"],
                        tokens=float(rule["capacity"]))
        BUCKETS[owner] = bucket
    return bucket.take(cost)

if __name__ == "__main__":           # 직접 실행하면 시험한다
    for i in range(1, 9):
        ok, wait = check("tester", "free")
        print(f"{i}번째 요청: {'통과' if ok else '거부'}  "
              f"남은 동전 {BUCKETS['tester'].tokens:.2f}  대기 {wait}s")
