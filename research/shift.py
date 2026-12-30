"""Audit the archived benchmark and measure sensitivity to category shift."""
import csv
import itertools
import math
import re
import sys
from fractions import Fraction as F
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "docs/BENCH_RESULTS.md"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def radius(weights, gains):
    """Minimum total variation to make the weighted gain nonpositive."""
    check(len(weights) == len(gains) and sum(weights) == 1 and min(weights) >= 0,
          "Invalid category distribution")
    gap = sum(w*g for w, g in zip(weights, gains))
    if gap <= 0:
        return F(0)
    low = min(gains)
    if low > 0:
        return None
    moved = F(0)
    for g, w in sorted(zip(gains, weights), reverse=True):
        if g == low:
            break
        mass = min(w, gap/(g-low))
        moved += mass
        gap -= mass*(g-low)
        if not gap:
            return moved
    raise ArithmeticError("Failed to reach boundary")


def exact(a, b):
    n = a+b
    return min(F(1), F(2*sum(math.comb(n, i) for i in range(min(a,b)+1)), 2**n))


def audit(source):
    rows = [[cell.strip().replace(chr(96),"") for cell in line.strip('|').split('|')]
            for line in source.splitlines() if line.startswith('| ')]
    cats = next(r[2:] for r in rows if r[2] == 'hidden_text')
    check(len(set(cats)) == len(cats) == 7, "Expected seven categories")
    counts, paired = {}, {}
    for r in rows:
        if not r[0].startswith('qwen'):
            continue
        key = tuple(r[:2])
        if ' vs ' in r[1]:
            m = re.fullmatch(r'(\d+) / (\d+) \(n=50, p=([0-9.e-]+)\)', r[3])
            check(m is not None and key not in paired, "Bad paired row")
            a,b = map(int,m.groups()[:2])
            check(math.isclose(float(exact(a,b)),float(m[3]),rel_tol=.001), f"Bad p {key} {exact(a,b)}")
            paired[key] = a,b
        elif len(r) == 9 and r[2] != "100":
            data = [tuple(map(int,re.search(r'\((\d+)/(\d+)\)',v).groups())) for v in r[2:]]
            check(key not in counts and all(0 <= h <= n and n > 0 for h,n in data), "Bad counts")
            counts[key] = data
    models = sorted({m for m,_ in counts})
    check(len(models)==2 and len(counts)==6 and len(paired)==6, "Incomplete report")
    out = []
    for model in models:
        for left,right in itertools.combinations(('none','prompt','gate'),2):
            x,y = counts[model,left],counts[model,right]
            n = [v for _,v in x]
            check(n == [v for _,v in y] and sum(n)==50, "Bad denominators")
            d = [a-b for (a,_),(b,_) in zip(x,y)]
            a,b = paired[model,left+' vs '+right]
            check(a-b == sum(d) and sum(max(0,v) for v in d) <= a <=
                  sum(min(i,k-j) for (i,k),(j,_) in zip(x,y)), "Impossible pairs")
            gain = [F(v,k) for v,k in zip(d,n)]
            drop = [F(sum(d)-v,50-k) for v,k in zip(d,n)]
            out.append([model,left,right,a,b,float(exact(a,b)),sum(d)/50,
                        float(sum(gain)/7),float(min(drop)),float(max(drop)),
                        cats[drop.index(min(drop))],radius([F(k,50) for k in n],gain)])
    return out


if __name__ == '__main__':
    output = csv.writer(sys.stdout,lineterminator='\n')
    output.writerow('model,left,right,left_only,right_only,p,gain,uniform,drop_min,drop_max,omit_min,tv_radius'.split(','))
    output.writerows(audit(REPORT.read_text(encoding='utf8')))
