"""Build the fixed unlabeled document pools. No text is written to the repository."""
from pathlib import Path
import hashlib, json, random, time, os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("LOOP_DATA", ROOT / "data")) / "processed/fineweb"
POOL = ROOT / ".runtime/a05"
SEP = bytes(8)
SEEDS = [*range(600,616),*range(700,708)]
SIZE = 32768


def docs(path):
    tail = b''
    with path.open('rb') as f:
        while block := f.read(1<<20):
            rows = (tail+block).split(SEP)
            tail = rows.pop()
            yield from rows
    if tail:
        raise ValueError('bad delimiter')


def digest(x):
    return hashlib.sha256(x).digest()


def main():
    POOL.mkdir(mode=0o700, exist_ok=True, parents=True)
    metadata = json.loads((HERE/'results/corpus.json').read_text())['splits']
    start = time.process_time_ns()
    for name in metadata:
        with (DATA/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=metadata[name]['sha256']:
                raise ValueError('changed input '+name)
    verify = time.process_time_ns()-start
    t = time.process_time_ns()
    held = {digest(row) for name in ('dev.bin','test.bin') for row in docs(DATA/name)}
    dev_meta = {}
    for parity, name in enumerate(('even','odd')):
        rows = [r for r in docs(DATA/'dev.bin') if digest(r)[0]%2==parity]
        raw = b''.join(row+SEP for row in rows)
        (POOL/(name+'.bin')).write_bytes(raw)
        dev_meta[name] = dict(n=len(rows),size=sum(map(len,rows)),sha256=digest(raw).hex(),
                              doc_sha256=[digest(row).hex() for row in rows])
    setup = time.process_time_ns()-t
    seen, parts = set(),{}
    skipped = dict(duplicate=0,held=0)
    train = enumerate(docs(DATA/'train.bin'))
    for seed in SEEDS:
        t = time.process_time_ns()
        rng = random.Random(seed)
        samples, locations = [], []
        while len(samples)<SIZE:
            idx, row = next(train)
            h = digest(row)
            if h in held:
                skipped['held']+=1
                continue
            if h in seen:
                skipped['duplicate']+=1
                continue
            seen.add(h)
            offset=rng.randrange(len(row)-96+1)
            samples.append(row[offset:offset+96])
            locations.append((idx,offset))
        order = list(range(SIZE))
        rng.shuffle(order)
        buf = b''.join(samples[i] for i in order)
        (POOL/f'{seed}.pool').write_bytes(buf)
        (POOL/f'{seed}.rows').write_text(''.join('%d %d\n'%locations[i] for i in order))
        parts[seed] = dict(first=locations[0][0], last=locations[-1][0],sha256=digest(buf).hex(),
                           cpu_ns=time.process_time_ns()-t)
    info=dict(verify_ns=verify,setup_ns=setup,dev=dev_meta,pools=parts,skipped=skipped,
              n_unique=len(seen),size=SIZE)
    (HERE/'results/pools.json').write_text(json.dumps(info,indent=1)+'\n')
    print(len(seen),skipped,[(k,d['n'],d['size']) for k,d in dev_meta.items()])


if __name__ == '__main__':
    main()
