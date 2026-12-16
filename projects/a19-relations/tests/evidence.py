"""A19 independent vote audit, using archived source spans instead of extraction.

This verifies the evidence for every retained vote and the resulting dictionary.
It does not check recall of definitions that were never retained.
"""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
SOURCES = ("shared/datasets/base-qa.jsonl", "shared/datasets/gen-qa.jsonl",
           "shared/datasets/diag/diag-qa.jsonl")
LINKS = {"of", "and", "for", "the", "on", "in", "to", "with", "at", "by"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def checked(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"checksum mismatch {path.name}")
    return raw


def exclusions(manifest):
    # The bank files are fixed exclusion sources. No A19 evaluation data are used.
    names, words, windows = set(), set(), set()
    for rel in SOURCES:
        for line in checked(ROOT/rel, manifest["sources"][rel]).splitlines():
            row = json.loads(line)
            q = row["q"].lower().encode("utf8")
            words.update(re.split(b"[^a-z]+", q))
            windows.update(q[end-16:end] for end in range(16, len(q)+1))
            for name in row["answers"] + [row.get(k) for k in ("entity", "capital", "continent")]:
                if name:
                    names.add(name.lower().encode("utf8"))
    return words | names, names, windows


def validate_definition(key, name, doc, start, end, banned):
    require(0 <= start < end <= len(doc), "invalid offset")
    span = doc[start:end]
    require(span == f"{name} ({key})".encode("ascii"), "wrong source bytes")
    require(not start or not doc[start-1:start].isalnum(), "not at ASCII word boundary")
    require(3 <= len(key) <= 6 and key.isalpha() and key.isupper(), "bad abbreviation")
    require(len(name) <= 59, "name too long")
    initials = ""
    chain = 0
    for token in name.split(" "):
        if token in LINKS:
            chain += 1
            require(initials and chain <= 2, "unexpected connector")
        else:
            require(2 <= len(token) <= 25 and token.isalpha() and token[0].isupper()
                    and token[1:].islower(), "invalid title token")
            chain = 0
            initials += token[0]
    require(chain == 0 and initials == key, "unmatched initials or trailing connector")
    words, names, windows = banned
    require(key.lower().encode() not in words, "excluded key")
    tokens = name.lower().encode().split()
    for a in range(len(tokens)):
        for b in range(a+1, len(tokens)+1):
            require(b" ".join(tokens[a:b]) not in names, "excluded name")
    lower = span.lower()
    require(all(lower[j-16:j] not in windows for j in range(16,len(lower)+1)),
            "shared 16-byte question span")


def check_pool(seed, archived, stats, banned):
    data = (ROOT/".runtime"/"a14"/f"{seed}.64.base").read_bytes()
    docs = data.split(bytes(8))
    require(docs.pop() == b"" and all(d and 0 not in d for d in docs), "document separators")
    require(sum(map(len, docs)) == 64*1024*1024, "wrong stream length")
    support = defaultdict(lambda: defaultdict(set))
    hashes = {}
    last = (-1,-1)
    for key, name, index, start, end, digest in archived["rows"]:
        require(0 <= index < len(docs) and (index, start)>last, "doc index or order")
        last = index, start
        if index not in hashes:
            hashes[index] = sha256(docs[index]).hexdigest()
        require(hashes[index] == digest, "source document hash")
        validate_definition(key, name, docs[index], start, end, banned)
        require(digest not in support[key][name], "duplicate document vote")
        support[key][name].add(digest)

    values = []
    ties = 0
    for key, group in sorted(support.items()):
        counts = {name:len(voters) for name,voters in group.items()}
        best = max(counts.values())
        choices = sorted(name for name, count in counts.items() if count == best)
        ties += len(choices) > 1
        values.append([key, choices[0], best, len(group), sum(counts.values())])
    require(values == archived["values"], "stored dictionary differs from vote reduction")
    verified = dict(votes=sum(row[4] for row in values), keys=len(values),
                    ambiguous=sum(row[3] > 1 for row in values))
    require(all(stats[k] == count for k,count in verified.items()), "summary mismatch")
    return dict(**verified, tied_winners=ties, voting_documents=len(hashes),
                stream_sha256=sha256(data).hexdigest())


def main():
    manifest = json.loads((PROJECT/"results/train.json").read_bytes())
    for f in ("PLAN.md", "common19.py", "extract.py"):
        checked(PROJECT/f, manifest["sources"][str((PROJECT/f).relative_to(ROOT))])
    training = json.loads(gzip.decompress(checked(PROJECT/"results/train.gz", manifest["sha"])))
    seeds = [str(i) for i in range(900,904)]
    require(sorted(training) == sorted(manifest["stats"]) == seeds, "pool mismatch")
    banned = exclusions(manifest)
    pools = {s:check_pool(s, training[s], manifest["stats"][s], banned) for s in seeds}
    totals = {k:sum(r[k] for r in pools.values()) for k in ("votes","keys","ambiguous")}
    print(json.dumps(dict(**totals, pools=pools, exclusions_checked=banned is not None)))


if __name__ == "__main__":
    main()
