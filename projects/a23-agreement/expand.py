"""Expand the first review, grouped by identical text with per-question exceptions."""
from freeze import D,P,read


def table(name):
    rows={}
    for line in (P/name).read_text().splitlines():
        i,tag,why=line.split('\t')
        assert int(i) not in rows and tag in {'Y','N','P','C'} and why
        rows[int(i)]=(tag,why)
    return rows


def main():
    samples=read(D/'blind.json')
    groups={}
    base,overrides=table('by_text.tsv'),table('exceptions.tsv')
    assert len(samples)==413 and set(overrides)<=set(range(len(samples)))
    rows=[]
    for i,item in enumerate(samples):
        group=groups.setdefault(item['text'],len(groups))
        tag,why=overrides.get(i,base[group])
        rows.append(f'{i}\t{tag}\t{why}\n')
    assert len(groups)==173 and set(base)==set(range(len(groups)))
    (P/'review.tsv').write_text(''.join(rows))


if __name__=='__main__':main()
