"""Compare two exact computations for a reversible, nonlinear seven-spin example.
Run using python -I -B exchange.py. The test is on a finite graph.
A works on all configurations, B on characters with a separate elimination.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
# Six edges with a nearby spectator spin controlling the exchange speed.
EDGES = ((0,1,4),(1,2,0),(2,3,5),(1,4,2),(2,5,3),(5,6,2))
TIMES = (2, 8, 32, 128)


def configurations(b, t):
    # Mean-zero resolvent at 1/t of minus the generator minus identity.
    # The (unneeded) constant eigenvalue is negative, never zero here.
    signs = list(product((-1,1),repeat=7))
    number = {x:i for i,x in enumerate(signs)}
    rows = [[0]*129 for _ in range(129)]
    for i,x in enumerate(signs):
        z = rows[i]
        z[i] += 2-2*t
        for k in range(7):
            y = list(x)
            y[k] = -x[k]
            z[i] += t
            z[number[tuple(y)]] -= t
        for c,(a,d,k) in zip(b,EDGES):
            if x[a] != x[d]:
                y = list(x)
                y[a],y[d] = x[d],x[a]
                change = 2*t*(2+c*x[k])
                z[i] += change
                z[number[tuple(y)]] -= change
        rows[i][128] = rows[128][i] = x[0]
    # Bareiss, bordering with the observable, using the upper triangle.
    # Switching the order of principal indices keeps the Schur ratio.
    last = 1
    for k in range(128):
        if rows[k][k] == 0:
            nxt = next(i for i in range(k+1,128) if rows[i][i])
            for i in range(k,129):
                for j in range(i+1,129):
                    rows[j][i] = rows[i][j]
            rows[k],rows[nxt] = rows[nxt],rows[k]
            for z in rows:
                z[k],z[nxt] = z[nxt],z[k]
        head = rows[k]
        pivot = head[k]
        for i in range(k+1,129):
            z = rows[i]
            sub = head[i]
            for j in range(i,129):
                z[j] = (z[j]*pivot-sub*head[j])//last
        last = pivot
    return Fraction(-2*t*rows[128][128],128*last)


def characters(b,t,simple=0):
    # Different matrix and elimination. Construct on character products
    # of signs. An exchange toggles endpoints, spectator multiplication
    # toggles its own bit. Delete the empty character from the start.
    matrix = {}
    for mask in range(1,128):
        r = {mask:1+t*(mask.bit_count()-1)}
        for weight,(v,w,other) in zip(b,EDGES):
            if ((mask >> v) ^ (mask >> w)) & 1:
                alt = mask ^ (1<<v) ^ (1<<w)
                for switch,rate in ((0,simple or 2),(1<<other,0 if simple else weight)):
                    if rate:
                        r[mask^switch] = r.get(mask^switch,0)+t*rate
                        r[alt^switch] = r.get(alt^switch,0)-t*rate
        matrix[mask] = r
    # Restrict to the connected component of the probe.
    todo = [1]
    reached = {1}
    while todo:
        for m in matrix[todo.pop()]:
            if m not in reached:
                todo.append(m)
                reached.add(m)
    matrix = {m:matrix[m] for m in reached}
    # Eliminate sparse rows by integer cross multiplication. Divide a
    # row only by its own content. Retain RHS at index 0.
    matrix[1][0] = t
    order = sorted(reached-{1},key=lambda m:(len(matrix[m]),-m.bit_count(),m))
    for k in order:
        r = matrix.pop(k)
        pivot = r.pop(k)
        assert pivot > 0 and 0 not in r
        for u in r:
            z = matrix[u]
            factor = z.pop(k)
            g = gcd(pivot,factor)
            left, right = pivot//g, factor//g
            for i in z:
                z[i] *= left
            for j,val in r.items():
                a = z.get(j,0)-right*val
                if a:
                    z[j] = a
                else:
                    z.pop(j,None)
            content = gcd(*z.values())
            if content > 1:
                for j in z:
                    z[j] //= content
    return Fraction(matrix[1][0],matrix[1][1])


def main():
    start = monotonic()
    digest = sha256()
    zero = (0,)*6
    refs = {}
    bounds = {}
    for t in TIMES:
        refs[t] = characters(zero,t)
        bounds[t] = [characters(zero,t,3),characters(zero,t,1)]
    total = list(product((-1,0,1), repeat=6))
    total.remove(zero)
    total.insert(0,zero)
    report = dict(complete=False, edges=EDGES, times=TIMES, verified_tables=0, comparisons=0,
                  agreement=True, inside_bounds=True,
                  linear_centre={t:str(v) for t,v in refs.items()},
                  comparisons_with_unequal_centre=0)
    high = {t:Fraction(-1) for t in TIMES}
    examples = {}
    for j,b in enumerate(total):
        for t in TIMES:
            first = configurations(b,t)
            second = characters(b,t)
            assert first == second, (b,t,first,second)
            lo,hi = bounds[t]
            assert lo <= first <= hi, (b,t,lo,first,hi)
            ratio = first/refs[t]
            if ratio > high[t]:
                examples[t] = b
                high[t] = ratio
            if ratio != 1:
                report['comparisons_with_unequal_centre'] += 1
            report['comparisons'] += 1
            digest.update(repr((b,t,first)).encode('ascii'))
        report['verified_tables'] = j+1
        report['complete'] = j+1 == len(total)
        report['max_ratio_to_linear_centre'] = {t:str(x) for t,x in high.items()}
        report['first_maximizers'] = examples
        report['wall_seconds'] = round(monotonic()-start,2)
        report['sha256'] = digest.hexdigest()
        OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['comparisons'],report['wall_seconds'])


if __name__ == '__main__':
    main()
