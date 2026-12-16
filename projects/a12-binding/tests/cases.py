"""Reproducible blind A12 paired probes. This module never loads a learner.

All indices and distances are measured in ASCII bytes. Delay is the distance
from the first digit of the target fact to the original query's prediction point.
No example text, answers or key strings are emitted on stdout.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from string import ascii_uppercase

OUT = Path(__file__).resolve().parents[3] / ".runtime/a12/cases.jsonl"
BANDS = ((128, 256), (512, 2048), (4096, 7400))
FORMS = (
    ("The crate marked {} goes to bay ", "Staff should move {} to loading bay "),
    ("Specimen {} was filed in drawer ", "The drawer assigned to {} is number "),
    ("The parcel tagged {} belongs in locker ", "Please deliver {} to locker number "),
    ("Manuscript {} appears on page ", "The entry for {} begins on page number "),
)

# Fillers are independent of the paired labels. Keep their alphabet free
# of digits and all-uppercase words. Every span ends on a sentence boundary.
PEOPLE = (
    "The visitor", "A local guide", "The photographer", "The caretaker",
    "A neighbor", "The reporter", "The gardener", "An artist", "A painter",
    "The student", "A young apprentice", "Our host", "The new manager",
    "A colleague", "The security guard", "An old friend", "A volunteer",
)
ACTIONS = (
    "watched the clouds", "crossed the lawn", "drew a sketch",
    "paused by the fountain", "looked across the courtyard", "closed the gate",
    "walked to the station", "stopped for a rest", "walked past the pond",
    "stepped outside", "watered the flowers", "opened an umbrella",
    "waited by the entrance", "called a friend", "looked up at the sky",
    "paused to listen", "returned from town", "noticed a robin in the hedge",
)
TIMES = (
    "", " as the rain eased", " before breakfast", " as dusk fell",
    " shortly before noon", " in the morning", " as a train passed by",
    " after a short break", " while the sun was out", " before sunset",
)
SHORT = (
    "Wind rose", "Rain fell", "The sun set", "A bird sang", "The air cooled",
    "The sky was red", "The sun came out", "The wind dropped", "Clouds appeared",
    "The path was damp", "The town was quiet", "The moon was bright",
    "A breeze picked up", "The birds flew away", "The wind died down",
    "The moon rose slowly", "The grass was still wet", "The trees cast shadows",
    "The light began to fade", "The air smelled of rain", "Rain covered the path",
    "The garden grew quiet", "The river was very calm", "It soon grew chilly",
    "The wind began to rise", "The morning was peaceful",
)
FILL = defaultdict(list)
for clause in [*SHORT, *(f"{who} {action}{when}" for who in PEOPLE for action in ACTIONS for when in TIMES)]:
    FILL[len(clause)+2].append(clause + ". ")
WIDTHS = sorted(FILL)
POSSIBLE = {0}
for n in range(1, BANDS[-1][1]+1):
    if any(n-w in POSSIBLE for w in WIDTHS):
        POSSIBLE.add(n)


def require(value, message):
    if not value:
        raise ValueError(message)


def paragraph(size, rng):
    sentences = []
    while size:
        options = [w for w in WIDTHS if size-w in POSSIBLE]
        width = rng.choice([w for w in options if w >= 33] or options)
        sentences.append(rng.choice(FILL[width]))
        size -= width
    return "".join(sentences)


def with_fact(size, other, rng):
    free = size-len(other)
    lead = rng.choice([k for k in range(free+1) if k in POSSIBLE and free-k in POSSIBLE])
    return paragraph(lead, rng) + other + paragraph(free-lead, rng)


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def keys(rng, used, slot):
    def fresh():
        while True:
            k = "".join(rng.choice(ascii_uppercase) for _ in range(5))
            if k not in used:
                used.add(k)
                return k

    key = fresh()
    if slot is None:
        other = fresh()
        while hamming(key, other) < 2:
            other = fresh()
    else:
        choices = [key[:slot]+c+key[slot+1:] for c in ascii_uppercase if c != key[slot]]
        other = rng.choice([x for x in choices if x not in used])
        used.add(other)
    return key, other, fresh()


def generate():
    layout, names, labels, filler = (Random(seed) for seed in range(12100, 12104))
    slots = [i % 5 for i in range(192)]
    layout.shuffle(slots)
    rows, used = [], set()
    for band, (low, high) in enumerate(BANDS):
        for near in (False, True):
            for first in (False, True):
                for original, rewrite in FORMS:
                    fact_size = len(original.format("ABCDE")) + 6
                    # Delay support cannot reveal whether the distractor is earlier.
                    delays = [d for d in range(low, high+1)
                              if d-fact_size in POSSIBLE and d-2*fact_size in POSSIBLE]
                    for _ in range(8):
                        key, other, absent = keys(names, used, slots.pop() if near else None)
                        a, b, distractor = [str(d)+f"{labels.randrange(1000):03}"
                                           for d in labels.sample(range(1, 10), 3)]
                        query = original.format(key)
                        other_fact = original.format(other) + distractor + ". "
                        delay = layout.choice(delays)
                        before = layout.randint(135, 415)
                        after = delay-fact_size
                        left = with_fact(before, other_fact, filler) if not first else paragraph(before, filler)
                        right = with_fact(after, other_fact, filler) if first else paragraph(after, filler)
                        bodies = [left+query+target+". "+right for target in (a, b)]
                        rows.append(dict(band=band, near=near, key=key, other=other,
                                         absent=absent, body=bodies, answers=[a, b],
                                         distractor=distractor, query=query,
                                         paraphrase=rewrite.format(key)))
    layout.shuffle(rows)
    for idx, row in enumerate(rows):
        row["id"] = idx
    return rows


def audit(raw):
    """Reparse bytes without relying on private generation variables."""
    names, orders, templates = set(), Counter(), Counter()
    slots, distances, min_suffix, longest = Counter(), defaultdict(list), 8192, 0
    for idx, line in enumerate(raw.decode("ascii").splitlines()):
        r = json.loads(line)
        require(r["id"] == idx and type(r["near"]) is bool, "schema")
        key, other, absent = (r[x] for x in ("key", "other", "absent"))
        for name in (key, other, absent):
            require(name not in names and re.fullmatch("[A-Z]{5}", name), "bad or reused key")
            names.add(name)
        near = r["near"]
        require((hamming(key, other) == 1) == near, "key separation")
        if near:
            slots[next(i for i in range(5) if key[i] != other[i])] += 1
        a, b = r["answers"]
        labels = (a, b, r["distractor"])
        require(all(re.fullmatch("[1-9][0-9]{3}", y) for y in labels), "digits")
        require(len({y[0] for y in labels}) == 3, "first digit")
        q, p = r["query"], r["paraphrase"]
        original, rewrite = q.replace(key, "{}"), p.replace(key, "{}")
        require((original, rewrite) in FORMS, "unexpected wording")
        for s in (q, p):
            require(s.isascii() and s.count(key) == 1 and not re.search(r"\d", s), "query content")
        d1, d2 = len(q.split(key)[1]), len(p.split(key)[1])
        require(3 <= d1 <= 24 and 8 <= d2 <= 24 and d1 != d2, "key distance")
        require(all(p[-8:] == p.replace(key, k)[-8:] for k in (other, absent)), "query suffix")
        left, right = r["body"]
        require(left[-32:] == right[-32:] and len(left) == len(right), "suffix equality")
        for body, y in zip((left,right), (a,b), strict=True):
            require(body.isascii() and re.findall(r"[A-Z]{5}", body) in ([key,other],[other,key]), "body keys")
            require(absent not in body and body.count(q) == 1 and p not in body, "key occurrence")
            require(sorted(re.findall(r"\d+",body)) == sorted([y,labels[2]]), "unexpected digits")
            require(q+y+". " in body and q.replace(key,other)+labels[2]+". " in body, "binding")
        pos = left.index(a)
        require(left[:pos]+b+left[pos+4:] == right and pos+4 <= len(left)-32, "counterfactual")
        delay = len(left)+len(q)-pos
        lo, hi = BANDS[r["band"]]
        require(lo <= delay <= hi, "delay band")
        first = pos < left.index(r["distractor"])
        orders[r["band"],near,first] += 1
        templates[r["band"],near,first,original] += 1
        distances[r["band"]].append(delay)
        min_suffix = min(min_suffix, len(left)-pos-4)
        longest = max(longest, len(left)+max(len(q),len(p)))
    require(len(orders)==12 and set(orders.values())=={32}, "counterbalancing")
    require(len(templates)==48 and set(templates.values())=={8}, "template balance")
    return dict(sha256=sha256(raw).hexdigest(), pairs=sum(orders.values()),
                unique_keys=len(names), near=sum(slots.values()), near_position_counts=slots,
                template_pairs=len(FORMS), min_same_tail_bytes=min_suffix, max_prompt_bytes=longest,
                bands=[dict(band=i, pairs=len(v), min_delay=min(v), max_delay=max(v),
                            target_first=orders[i,True,True]+orders[i,False,True],
                            near=orders[i,True,True]+orders[i,True,False])
                       for i,v in sorted(distances.items())])


if __name__ == "__main__":
    data = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in generate()).encode("ascii")
    audit(data)
    OUT.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(json.dumps(audit(OUT.read_bytes()), sort_keys=True))
