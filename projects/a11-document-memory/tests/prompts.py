"""Frozen ASCII counterfactual prompts for A11. No model or corpus access.

A prediction prompt is body[i] + query, or body[i] + paraphrase. Delay is
measured from the first digit in the target fact to the next predicted byte.
Both query forms have the same length.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
import string

OUT = Path(__file__).resolve().parents[3] / ".runtime/a11/prompts.jsonl"
BANDS = ((64, 128), (513, 2048), (4097, 7500))
QUERY = "The label for item {} is "
REWRITE = "Item {} carries the code "
FACT = re.compile(r"The label for item ([A-Z]{4}) is ([1-9][0-9]{3})\. ")
SIZE = len(QUERY.format("ABCD")) + 6

# Independent of keys, labels and ordering. These fragments contain no digits.
SUBJECTS = (
    "The clerk", "A librarian", "An archivist", "The evening staff",
    "A museum guide", "A member of the team", "The assistant", "The curator",
    "The visiting scholar", "An intern", "The new volunteer", "The caretaker",
    "A technician", "The head of the department", "Our colleague",
)
ACTIONS = (
    "opened the windows", "sorted the mail", "moved the desk",
    "filed the receipts", "inspected the shelf", "returned the keys",
    "spoke to a visitor", "took a break", "examined the drawings",
    "folded the map", "checked the clock", "tidied the workbench",
    "closed the door", "watered the plants", "carried in a box",
    "reviewed the records", "read the note", "set the papers aside",
)
TIMES = ("", " before lunch", " in the afternoon", " shortly after dawn",
         " after the meeting", " while it was quiet", " before leaving",
         " as the rain began", " at the end of the day")
SHORT = ("It rained", "It was wet", "It was cold", "It was quiet", "It grew dark",
         "The sun rose", "A bell rang", "A cat slept", "The air was dry",
         "A bird flew away", "The sky darkened", "Rain was falling",
         "The door was open", "The room was warm", "The hall was empty",
         "The day was cloudy", "The lights came on", "A light breeze blew",
         "The clock was ticking", "The old fan was noisy", "A dog barked outside",
         "The afternoon was warm", "The streets were empty")
SENTENCES = defaultdict(list)
for text in [*SHORT, *(f"{a} {v}{t}" for a in SUBJECTS for v in ACTIONS for t in TIMES)]:
    SENTENCES[len(text)+2].append(text + ". ")
LENGTHS = sorted(SENTENCES)
POSSIBLE = {0}
for n in range(1, BANDS[-1][1]+1):
    if any(n-k in POSSIBLE for k in LENGTHS):
        POSSIBLE.add(n)


def fill(n, rng):
    result = []
    while n:
        candidates = [k for k in LENGTHS if n-k in POSSIBLE]
        long_enough = [k for k in candidates if k >= 31]
        size = rng.choice(long_enough or candidates)
        result.append(rng.choice(SENTENCES[size]))
        n -= size
    return "".join(result)


def insert(n, fact, rng):
    """Replace a span of filler without changing target offset or query delay."""
    free = n-len(fact)
    start = rng.choice([k for k in range(free+1) if k in POSSIBLE and free-k in POSSIBLE])
    return fill(start, rng) + fact + fill(free-start, rng)


def generate():
    keys = Random(110001)
    labels = Random(110002)
    layout = Random(110003)
    text = Random(110004)
    used = set()

    def key():
        while True:
            candidate = "".join(keys.choice(string.ascii_uppercase) for _ in range(4))
            if candidate not in used:
                used.add(candidate)
                return candidate

    result = []
    for band, (low, high) in enumerate(BANDS):
        orders = [False, True] * 64
        layout.shuffle(orders)
        # Only use delays feasible for either placement of the distractor.
        delays = [d for d in range(low, high+1)
                  if d-SIZE in POSSIBLE and d-2*SIZE in POSSIBLE]
        for target_first in orders:
            query_key, other_key = key(), key()
            a, b, distract = [str(d) + f"{labels.randrange(1000):03}" for d in labels.sample(range(1, 10), 3)]
            other = QUERY.format(other_key) + distract + ". "
            delay = layout.choice(delays)
            before = layout.randint(90, 270)
            after = delay - SIZE
            front = insert(before, "" if target_first else other, text)
            back = insert(after, other if target_first else "", text)
            query = QUERY.format(query_key)
            bodies = [front + query + y + ". " + back for y in (a, b)]
            result.append(dict(band=band, delay=delay, body=bodies, query=query,
                               paraphrase=REWRITE.format(query_key), answers=[a, b]))
    layout.shuffle(result)
    for idx, row in enumerate(result):
        row["id"] = idx
    return result


def audit(raw):
    groups = defaultdict(list)
    order = Counter()
    keys = set()
    for idx, line in enumerate(raw.decode("ascii").splitlines()):
        r = json.loads(line)
        query, para = r["query"], r["paraphrase"]
        a, b = r["answers"]
        assert r["id"] == idx and len(query) == len(para) and query[-4:] != para[-4:]
        assert a[0] != b[0] and query.isascii() and para.isascii()
        lo, hi = BANDS[r["band"]]
        assert lo <= r["delay"] <= hi
        left, right = r["body"]
        assert left[-32:] == right[-32:] and len(left) == len(right)
        markers = []
        for body, target in zip(r["body"], r["answers"], strict=True):
            assert body.isascii() and body.count(query) == 1 and para not in body
            assert len(re.findall(r"\d",body)) == 8 and body.count(target) == 1
            found = list(FACT.finditer(body))
            assert len(found) == 2
            wanted = next(m for m in found if QUERY.format(m[1]) == query)
            other = next(m for m in found if m != wanted)
            assert wanted[2] == target and wanted[1] != other[1] and other[2] not in (a, b)
            assert REWRITE.format(wanted[1]) == para
            assert len(body) + len(query) - wanted.start(2) == r["delay"]
            assert (body+query).count(query) == 2
            markers.append((wanted.start(2), wanted[1], other[1], wanted.start() < other.start()))
        assert markers[0] == markers[1]
        pos, key, distractor, first = markers[0]
        assert pos+4 <= len(left)-32 and left[:pos]+b+left[pos+4:] == right
        assert key not in keys and distractor not in keys
        keys.update((key,distractor))
        groups[r["band"]].append(r["delay"])
        order[r["band"]] += int(first)
    assert set(groups) == set(range(3))
    assert all(len(groups[k]) == 128 and order[k] == 64 for k in groups)
    return dict(sha256=sha256(raw).hexdigest(), pairs=len(keys)//2, distinct_keys=len(keys),
                query_bytes=SIZE-6, unchanged_suffix_bytes_minimum=32,
                bands=[dict(band=k, pairs=len(v), target_first=order[k],
                            delay_min=min(v), delay_max=max(v)) for k,v in sorted(groups.items())])


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, separators=(",",":"))+"\n" for r in generate()).encode("ascii")
    audit(raw)
    OUT.write_bytes(raw)
    print(json.dumps(audit(OUT.read_bytes()), sort_keys=True))
