"""공통 머리말을 캐시했을 때 계산량이 얼마나 줄어드는지 확인한다."""
import hashlib
import unicodedata

BLOCK = 16                      # 블록 한 개에 담는 토큰 수
PREFILL_MS_PER_BLOCK = 1.8      # 블록 한 개를 계산하는 데 걸리는 시간(ms)

SYSTEM = "너는 사내 규정을 안내하는 도우미다. " * 12      # 공통 지시문
QUESTIONS = ["연차는 며칠인가요?",
             "출장비는 어떻게 정산하나요?",
             "재택근무 신청 절차가 궁금합니다.",
             "연차는 며칠인가요?",
             "경조사 휴가는 몇 일인가요?"]


def pad(text, width):
    w = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1
            for c in text)
    return text + " " * max(0, width - w)


def to_blocks(text):
    """글을 16글자짜리 블록으로 자른다(실제로는 토큰 단위로 자른다)."""
    return [text[i:i + BLOCK] for i in range(0, len(text), BLOCK)]


def key_of(prev_key, block):
    """앞 블록까지의 열쇠와 이번 블록을 합쳐 새 열쇠를 만든다."""
    return hashlib.sha256(
        (prev_key + block).encode("utf-8")).hexdigest()[:12]


cache = set()                   # 이미 계산해 둔 블록의 열쇠
print(f"블록 {BLOCK}글자 · 블록 한 개 계산에 {PREFILL_MS_PER_BLOCK}ms\n")
print(pad("질문", 34) + "전체블록  적중  계산  걸린시간   절약")
print("-" * 72)

total_saved = 0.0
for q in QUESTIONS:
    blocks = to_blocks(SYSTEM + q)
    prev, hit, miss = "", 0, 0
    for blk in blocks:
        prev = key_of(prev, blk)        # 앞의 내용이 같아야 열쇠도 같다
        if prev in cache:
            hit += 1
        else:
            cache.add(prev)
            miss += 1
    spent = miss * PREFILL_MS_PER_BLOCK
    full = len(blocks) * PREFILL_MS_PER_BLOCK
    total_saved += full - spent
    print(pad(q, 34) + f"{len(blocks):7d}{hit:6d}{miss:6d}"
          f"{spent:9.1f}ms{full - spent:8.1f}ms")

print("-" * 72)
print(f"아낀 시간 합계 {total_saved:.1f}ms  "
      f"(캐시에 담긴 블록 {len(cache)}개)")
