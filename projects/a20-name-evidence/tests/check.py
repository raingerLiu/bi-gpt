"""A20 independent raw-byte and candidate-support audit; stdout JSON only."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
RES = HERE / "results"
OLD = HERE.parent / "a19-relations/results"
SEP = bytes(8)
SEEDS = (900,901,902,903)
LINKS = {"of", "and", "for", "the", "on", "in", "to", "with", "at", "by"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def packed(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"bad archive hash {path.name}")
    return json.loads(gzip.decompress(raw))


def validate_prompts(data):
    lo, hi = data["range"]
    require((lo, hi) == (458752,720896), "unexpected source range")
    rows = data["records"]
    need = defaultdict(list)
    unique = set()
    for row in rows:
        key, name, reverse, idx = row[:4]
        require(reverse == 1 and lo <= idx < hi, "wrong direction or split")
        require((key, name) not in unique, "duplicate query")
        unique.add((key,name))
        need[idx].append(row)
    # Independently reconstruct the length-prefixed prompt archive from train.bin.
    h, archive = sha256(), sha256()
    doc_ids = set()
    row_number = 0
    carry = b""
    count = truncated = 0
    with (ROOT/"data/processed/fineweb/train.bin").open("rb") as source:
        while chunk := source.read(1<<20):
            h.update(chunk)
            docs = (carry+chunk).split(SEP)
            carry = docs.pop()
            for doc in docs:
                expected = need.get(row_number)
                row_number += 1
                if not expected:
                    continue
                digest = sha256(doc).hexdigest()
                require(digest not in doc_ids, "duplicate source document")
                doc_ids.add(digest)
                for row in expected:
                    k, v, _, _, start, stop, saved, length, phash, *overlap = row
                    require(len(overlap)==4 and all(f in (0,1) for f in overlap), "flags")
                    require(saved == digest and 0<=start<stop<=len(doc), "document or offset")
                    require(doc[start:stop] == f"{k} ({v})".encode("ascii"), "incorrect span")
                    require(not start or not doc[start-1:start].isalnum(), "key boundary")
                    require(len(doc[max(start-32,0):stop+32])==length, "wrong local fragment")
                    require(re.fullmatch("[A-Z]{3,6}", k) and len(v)<=59, "key or name")
                    terms = v.split(" ")
                    require(all(w in LINKS or re.fullmatch("[A-Z][a-z]{1,24}",w)
                                for w in terms), "word form")
                    require("".join(w[0] for w in terms if w not in LINKS)==k, "initials")
                    end = stop-1-len(v)
                    prompt = doc[:end][-128:]
                    require(prompt.endswith(k.encode()+b" ("), "wrong question ending")
                    require(sha256(prompt).hexdigest() == phash, "truncation hash")
                    require(v.lower().encode() not in prompt.lower(), "answer in prompt")
                    archive.update(bytes([len(prompt)])+prompt)
                    count += 1
                    truncated += end>128
    require(count==len(rows) and not carry, "missing documents")
    require(archive.hexdigest() == data["prompts"], "aggregate prompt hash")
    return doc_ids, dict(records=count, documents=len(doc_ids), truncated=truncated,
                         train_sha256=h.hexdigest(), prompts_sha256=archive.hexdigest())


def check_scores(options, prediction, model):
    rows, rotated, choices = prediction
    counts = [[name, len(group), sum(r[2] for r in group), sum(r[3] for r in group)]
              for name,group in sorted(options.items())]
    require([r[:4] for r in rows]==counts and len(rotated)==len(rows), "candidate set differs")
    require(len(choices)==6, "choice count")
    if not rows:
        require(all(i==-1 for i in choices), "empty candidates")
        return [None]*6

    def weighted(mask, arm="rank"):
        return sum(v for bit,v in enumerate(model[arm]["weights"]) if mask & (1<<bit))

    scores = [weighted(r[4]) for r in rows]
    top = lambda values: values.index(max(values))
    best = top(scores)
    expect = [top([r[1] for r in rows]), top([(r[3],r[2],r[1]) for r in rows]),
              top([weighted(r[4],"blind") for r in rows]), best,
              best if scores[best] >= model["rank"]["threshold"] else -1,
              top([weighted(bits) for bits in rotated])]
    require(choices==expect, "wrong selected candidate")
    return [rows[i][0] if i>=0 else None for i in choices]


def check_pool(seed, rows, doc_ids, known, name_meta, predictions, model):
    names = packed(ROOT/".runtime/a20"/f"{seed}.names", name_meta["sha"])
    require(len(names)==name_meta["keys"], "name count")
    outputs = packed(RES/f"{seed}.outputs.gz", predictions["sha"])
    found = {}
    stats = Counter()
    for row, prediction in zip(rows, outputs, strict=True):
        k,v = row[:2]
        if k in known:
            require(prediction is None, "forward key should be excluded")
            continue
        stats["missing"] += 1
        options = names.get(k,{})
        freq, rule, blind, rank, selective, swapped = check_scores(options, prediction, model)
        for tag,pred in zip(("freq","rule","blind","rank","selective","swapped"),
                            (freq,rule,blind,rank,selective,swapped)):
            stats[tag+"_hits"] += pred==v
        stats["any"] += bool(options)
        if v not in options:
            require(rank != v, "unindexed hit")
            continue
        stats["found"] += 1
        stats["many"] += len(options)>1
        found[k,v] = (options[v], rank==v)
    del outputs, names

    # Scan all training documents for each correct candidate independently, so
    # an unindexed mention cannot silently count as a clean support document.
    by_word = defaultdict(list)
    for key,name in found:
        by_word[name.split()[0].encode()].append((key,name))
    key_token = re.compile(rb"(?<![A-Za-z0-9])[A-Z]{3,6}(?![A-Za-z0-9])")
    first_word = re.compile(rb"(?<![A-Za-z0-9])([A-Z][a-z]{1,24}) ")
    base = (ROOT/".runtime/a14"/f"{seed}.64.base").read_bytes()
    docs = base.split(SEP)
    require(not docs.pop() and sum(map(len,docs))==64*1024*1024, "training stream")
    mentions = defaultdict(set)
    for idx, doc in enumerate(docs):
        require(sha256(doc).hexdigest() not in doc_ids, "training document overlap")
        for m in first_word.finditer(doc):
            for item in by_word.get(m[1], ()):
                value = item[1].encode()
                end = m.start()+len(value)
                if doc.startswith(value,m.start()) and not doc[end:end+1].isalnum():
                    mentions[item].add(idx)
    for (key,name),(support,hit) in found.items():
        tag, value = key.encode(),name.encode()
        indexed = {r[0] for r in support}
        require(len(indexed)==len(support)>0, "invalid document multiplicity")
        require(indexed==mentions[key,name], "incomplete supporting documents")
        for idx,pos,full,code in support:
            doc=docs[idx]
            require(0<=pos<len(doc) and doc[pos:pos+len(value)]==value, "training evidence offset")
            require(full in (0,1) and (tag in key_token.findall(doc))==code, "code cooccurrence")
        no_token = not any(r[3] for r in support)
        no_substring = not any(tag in docs[idx] for idx in indexed)
        stats["supports"] += len(indexed)
        stats["alone"] += no_token
        stats["alone_hits"] += no_token and hit
        stats["without_upper_substring"] += no_substring
        stats["without_upper_substring_hits"] += no_substring and hit
    return dict(stats)


def main():
    data = read(RES/"data.json")
    doc_ids, prompts = validate_prompts(data)
    mapping = packed(OLD/"train.gz",read(OLD/"train.json")["sha"])
    def trials(*tags):
        return {t["seed"]:t for tag in tags for t in read(RES/f"{tag}.json")["trials"]}
    names, scores, fits = trials("pilot","rest"),trials("score"),trials("fit")
    pools = {seed:check_pool(seed,data["records"],doc_ids,
                             {v[0] for v in mapping[str(seed)]["values"]},
                             names[seed],scores[seed],fits[seed]) for seed in SEEDS}
    total=Counter()
    for stats in pools.values():
        total.update(stats)
    print(json.dumps(dict(prompts=prompts, pools=pools, **total),sort_keys=True))


if __name__=="__main__":
    main()
