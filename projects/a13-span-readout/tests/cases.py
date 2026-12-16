"""A13 paired, blind readout checks. No learner, dataset or previous probe inputs.

All offsets count ASCII bytes. Both facts are complete independent sentences.
A pair changes only the requested value; target_first describes physical order.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
from string import ascii_uppercase, digits
import json
import re

OUT = Path(__file__).resolve().parents[3] / ".runtime/a13/cases.jsonl"
BANDS = ((100, 256), (512, 2048), (4096, 7000))
FORMS = (
    ("Station {key} logs {attr} as ", "At station {key}, the {attr} tag reads ", ("arrival", "dispatch")),
    ("For beacon {key}, the {attr} token is ", "Beacon {key} uses the {attr} token ", ("dawn", "dusk")),
    ("Pump {key} has {attr} seal ", "The {attr} seal on pump {key} is marked ", ("inlet", "outlet")),
    ("On loom {key} the {attr} mark is ", "The {attr} mark assigned to loom {key} reads as ", ("warp", "weft")),
)
PEOPLE = (
    "A traveler", "The young musician", "A passing cyclist", "The teacher", "Our guide",
    "The gardener", "The artist", "A guest", "Our friend", "The chef", "An elderly resident",
    "A student", "A local resident", "The photographer", "The reporter", "A florist",
)
ACTIONS = (
    "paused in the shade", "walked toward the river", "sat by the lake", "admired the view",
    "stepped into the garden", "stood by the gate", "sheltered under a tree",
    "listened to the birds", "made a pot of tea", "went to the bakery", "sketched the bridge",
    "visited the park", "enjoyed a quiet meal", "wandered down the lane", "went back to town",
    "watched the swallows", "rested by the fountain", "explored the back streets",
)
TIMES = ("", " during a break", " before noon", " after lunch", " as the sun sank",
         " early in the morning", " as the sky cleared", " just before sunset",
         " in the afternoon", " as the clouds parted", " as a breeze picked up")
SHORT = (
    "It rained", "It was hot", "Rain ceased", "It grew cold", "The air moved",
    "It grew darker", "The sun was low", "The wind stopped", "The air was still",
    "The path was muddy", "The sky was overcast", "A light wind blew",
    "Rain fell overnight", "A bird began to sing", "A breeze stirred the leaves",
    "A cloud crossed the sun", "A breeze shook the trees", "White clouds drifted by",
)
FILL = defaultdict(list)
for sentence in [*SHORT, *(f"{p} {a}{t}" for p in PEOPLE for a in ACTIONS for t in TIMES)]:
    FILL[len(sentence)+2].append(sentence+". ")
WIDTHS = sorted(FILL)
FEASIBLE = {0}
for n in range(1, 7001):
    if any(n-w in FEASIBLE for w in WIDTHS):
        FEASIBLE.add(n)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def filler(n, rng):
    words = []
    while n:
        possible = [w for w in WIDTHS if n-w in FEASIBLE]
        w = rng.choice([k for k in possible if k >= 33] or possible)
        words.append(rng.choice(FILL[w]))
        n -= w
    return "".join(words)


def distance(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


def strings(rng, n, alphabet):
    return "".join(rng.choice(alphabet) for _ in range(n))


def design():
    rng = Random(130010)
    rows = []
    # Per band and value alphabet, equally many records of each length.
    for cell, (kind, near) in enumerate((("single", False), ("single", True), ("double", False))):
        for band in range(3):
            for value_type in ("digits", "letters"):
                for target_first in (False, True):
                    forms = [(i, j) for i in range(len(FORMS)) for j in range(2)] * 2
                    rng.shuffle(forms)
                    for idx, (form, attr) in enumerate(forms):
                        length = (3, 5, 7)[(idx+cell+band) % 3]
                        rows.append(dict(kind=kind, near=near, band=band, value_type=value_type,
                                         length=length, target_first=target_first, form=form, attr=attr))
    rng.shuffle(rows)
    return rows


def assign(rows):
    # Disjoint random streams. Exclude any accidental occurrence of a short
    # value inside a longer one or a key. No key is reused across documents.
    values = Random(130011)
    keys = Random(130012)
    used_values, used_keys = set(), set()

    def contains_value(s):
        return any(s[i:i+k] in used_values for k in (3,5,7) for i in range(len(s)-k+1))

    for row in sorted(rows, key=lambda r:r["length"]):
        n = row["length"]
        alphabet = digits if row["value_type"] == "digits" else ascii_uppercase
        triple = []
        while len(triple) < 3:
            y = strings(values, n, alphabet)
            if y[0] == "0" or contains_value(y) or any(y[0] == other[0] for other in triple):
                continue
            triple.append(y)
            used_values.add(y)
        row["answers"], row["distractor"] = triple[:2], triple[2]

    for row in rows:
        size = keys.randint(5,7)
        def fresh():
            while True:
                name = strings(keys, size, ascii_uppercase)
                if not contains_value(name) and name not in used_keys:
                    used_keys.add(name)
                    return name
        name = fresh()
        if row["kind"] == "double":
            other = name
        elif row["near"]:
            while True:
                i = keys.randrange(size)
                other = name[:i]+keys.choice(ascii_uppercase)+name[i+1:]
                if other not in used_keys and not contains_value(other):
                    used_keys.add(other)
                    break
        else:
            other = fresh()
            while distance(name,other) <= 1:
                other = fresh()
        absent = fresh()
        while absent in name or absent in other:
            absent = fresh()
        row.update(key=name, other=other, absent_key=absent)


def generate():
    rows = design()
    assign(rows)
    layout, text = Random(130013), Random(130014)
    for idx, row in enumerate(rows):
        original, rewrite, attrs = FORMS[row.pop("form")]
        attr = row.pop("attr")
        a = attrs[attr]
        b = attrs[1-attr] if row["kind"] == "double" else a
        q = original.format(key=row["key"], attr=a)
        d = original.format(key=row["other"], attr=b)
        p = rewrite.format(key=row["key"], attr=a)
        alternate = rewrite.format(key=row["other"], attr=b)
        absent = rewrite.format(key=row["absent_key"], attr=a)
        low, high = BANDS[row["band"]]
        lengths = list(map(len,(q, p, alternate, absent)))
        n = row["length"]
        middle = layout.randint(34, (62, 580, 1500)[row["band"]])
        # Both values fall in the specified distance band for every question.
        min_tail = max(33, low - n - 2 - min(lengths))
        max_tail = high - 2*(n+2) - max(len(q),len(d)) - middle - max(lengths)
        require(min_tail <= max_tail, "infeasible layout")
        left = filler(layout.randint(81,285), text)
        gap = filler(middle, text)
        right = filler(layout.randint(min_tail,max_tail), text)
        distractor = d + row["distractor"] + ". "
        if row["target_first"]:
            right = gap + distractor + right
        else:
            left = left + distractor + gap
        bodies = [left+q+y+". "+right for y in row["answers"]]
        row.update(id=idx, body=bodies, query=q, paraphrase=p, alternate=alternate, absent=absent,
                   delay=len(bodies[0])-len(left))
    return rows


def audit(raw):
    cells, lengths, distances, key_sizes = Counter(), Counter(), defaultdict(list), Counter()
    keys, values = set(), set()
    longest = 0
    min_suffix = 8192
    for idx, line in enumerate(raw.decode("ascii").splitlines()):
        row = json.loads(line)
        key, other, absent = row["key"], row["other"], row["absent_key"]
        kind, band, near = row["kind"], row["band"], row["near"]
        require(row["id"]==idx and type(near) is bool and band in range(3), "metadata")
        require(kind in ("single","double") and (kind=="double") == (key==other), "key identity")
        require((distance(key,other)==1) == near, "near condition")
        for name in {key,other,absent}:
            require(re.fullmatch("[A-Z]{5,7}",name) and name not in keys, "invalid key")
            keys.add(name)
        key_sizes[len(key)] += 1
        y0,y1 = row["answers"]
        d = row["distractor"]
        n = row["length"]
        require(len({y0[0],y1[0],d[0]})==3 and n in (3,5,7), "answer contrast")
        for y in (y0,y1,d):
            regex = "[1-9][0-9]*" if row["value_type"]=="digits" else "[A-Z]+"
            require(len(y)==n and re.fullmatch(regex,y) and y not in values, "invalid label")
            values.add(y)
        q,p,alt,neg = row["query"],row["paraphrase"],row["alternate"],row["absent"]
        require(p[-7:]==alt[-7:]==neg[-7:] and len({p,alt,neg})==3, "query mismatch")
        require(p.replace(key,absent)==neg and (kind=="double" or p.replace(key,other)==alt),
                "counterquery")
        for query, name in ((q,key),(p,key),(alt,other),(neg,absent)):
            require(query.isascii() and re.findall("[A-Z]{3,}|[0-9]+",query)==[name], "query content")
            require(3<=len(query.split(name)[1])<=28, "query distance")
        first,second = row["body"]
        pos = first.index(y0)
        require(first[:pos]+y1+first[pos+n:]==second and first[-32:]==second[-32:], "pair difference")
        require(row["delay"]==len(first)+len(q)-pos, "delay")
        min_suffix = min(min_suffix,len(first)-pos-n)
        low,high = BANDS[band]
        distractor_pos = first.index(d)
        require(row["target_first"]==(pos<distractor_pos), "order")
        for body,y in ((first,y0),(second,y1)):
            expected = [key,y,other,d] if row["target_first"] else [other,d,key,y]
            require(body.isascii() and re.findall("[A-Z]{3,}|[0-9]+",body)==expected, "body leakage")
            require(body.count(q)==1 and q+y+". " in body and absent not in body, "query occurrence")
            require(p not in body and alt not in body and neg not in body, "literal paraphrase")
            for name,v in ((key,y),(other,d)):
                where = body.index(v)
                start = body.rindex(name,0,where)
                require(1<=where-start-len(name)<=24, "fact separation")
                for prompt in (q,p,alt,neg):
                    delay = len(body)+len(prompt)-where
                    require(low<=delay<=high, "delay not in band")
                    longest=max(longest,len(body)+len(prompt))
        distances[band].append(row["delay"])
        cells[kind,band,near,row["target_first"],row["value_type"]] += 1
        lengths[kind,n,row["value_type"]] += 1
    require(len(cells)==36 and set(cells.values())=={16}, "stratum balance")
    require(len(lengths)==12 and all(v==(64 if k[0]=="single" else 32) for k,v in lengths.items()),
            "length balance")
    for token in keys|values:
        require(all(token[i:i+k] not in values for k in (3,5) if k<len(token)
                    for i in range(len(token)-k+1)), "embedded label")
    return dict(sha256=sha256(raw).hexdigest(), rows=sum(cells.values()), single=384,double=192,
                near_single=192, unique_keys=len(keys), unique_values=len(values),
                key_length_counts=key_sizes, min_unchanged_tail=min_suffix, max_prompt_bytes=longest,
                bands=[dict(band=k,n=len(v),min_delay=min(v),max_delay=max(v)) for k,v in sorted(distances.items())])


if __name__ == "__main__":
    data = "".join(json.dumps(r,separators=(",",":"))+"\n" for r in generate()).encode("ascii")
    audit(data)
    OUT.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    OUT.write_bytes(data)
    print(json.dumps(audit(OUT.read_bytes()),sort_keys=True))
