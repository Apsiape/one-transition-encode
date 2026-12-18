"""Check the nonlinear one-site argument in FINAL.md on seven spins.
python -I -B root_change.py. Values below a pole are algebraic resolvents,
not convergent Laplace integrals. Bias 1/5, refresh 2, root rate 2 +/- 1.
The sparse elimination routine for the second engine is from exchange.py.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
EDGES = ((0,1,4),(1,2,0),(2,3,5),(1,4,2),(2,5,3),(5,6,2))
TIMES = (2,7,23,127)


def actual(b,t,eps):
    # Configurations in square-root probability coordinates. Shift by
    # -2I, add I/t, scale by 5t. A single refresh is [1 -2;-2 4]/5.
    signs = list(product((0,1),repeat=7))
    number = {x:i for i,x in enumerate(signs)}
    rows = [[0]*129 for _ in range(129)]
    for i,x in enumerate(signs):
        z = rows[i]
        z[i] = 5-10*t
        for k in range(7):
            y = list(x)
            y[k] = 1-x[k]
            rate = 2+eps if k == 0 else 2
            z[i] += t*rate*(4 if x[k] else 1)
            z[number[tuple(y)]] -= 2*t*rate
        for c,(a,d,k) in zip(b,EDGES):
            if x[a] != x[d]:
                y = list(x)
                y[a],y[d] = x[d],x[a]
                change = 5*t*(5+c*(5*x[k]-1))
                z[i] += change
                z[number[tuple(y)]] -= change
        zeroes = x.count(0)
        rows[i][128] = rows[128][i] = (1<<(zeroes+1)) if x[0] else -(1<<(zeroes-1))
    # No principal pivot can vanish. -5/t is a nonintegral rational
    # and hence cannot be an eigenvalue of the corresponding integer matrix.
    last = 1
    negative = 0
    for k in range(128):
        head = rows[k]
        pivot = head[k]
        assert pivot != 0
        negative += int((pivot>0) != (last>0))
        for i in range(k+1,129):
            z = rows[i]
            sub = head[i]
            for j in range(i,129):
                z[j] = (z[j]*pivot-sub*head[j])//last
        last = pivot
    # One negative direction from the constant sector has zero overlap.
    return Fraction(-5*t*rows[128][128],5**7*last),negative-1


def absorbed(b,t,eps):
    # Orthonormal X=(5 bit-1)/2 has X^2=1+3 X/2. The speed on an edge is
    # 5+2 b X_spectator. Absorb the high-degree part before rank-one update.
    matrix = {}
    for mask in range(1,128):
        diag = 2*(mask.bit_count()-1)
        if mask&1 and mask != 1:
            diag += eps
        r = {mask:1+t*diag}
        for weight,(v,w,other) in zip(b,EDGES):
            if ((mask >> v) ^ (mask >> w)) & 1:
                alt = mask ^ (1<<v) ^ (1<<w)
                base = 5+3*weight if mask&(1<<other) else 5
                for switch,rate in ((0,base),(1<<other,2*weight)):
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
    total = list(product((-1,0,1),repeat=6))
    total.remove(zero)
    total.insert(0,zero)
    report = dict(complete=False, edges=EDGES, times=TIMES, verified_tables=0,
                  comparisons=0, agreement=True, naive_discrepancies=0,
                  extra_negative_direction={str(t):0 for t in TIMES},
                  baseline='bias 1/5, refresh 2, exchange 5 + b (5 spectator_bit - 1)')
    for j,b in enumerate(total):
        for t in TIMES:
            centre = absorbed(b,t,0)
            for eps in (-1,1):
                real,inertia = actual(b,t,eps)
                g = absorbed(b,t,eps)
                assert g > 0 and 1+eps*g != 0
                reconstructed = g/(1+eps*g)
                assert reconstructed == real and inertia == int(1+eps*g<0)
                if eps == 1:
                    assert inertia == 0 and 0 < real < 1
                else:
                    report['extra_negative_direction'][str(t)] += inertia
                if g != centre:
                    report['naive_discrepancies'] += 1
                digest.update(repr((b,t,eps,real,inertia)).encode('ascii'))
                report['comparisons'] += 1
        report['verified_tables'] = j+1
        report['complete'] = j+1 == len(total)
        report['wall_seconds'] = round(monotonic()-start,2)
        report['sha256'] = digest.hexdigest()
        OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['comparisons'],report['naive_discrepancies'],report['wall_seconds'])


if __name__ == '__main__':
    main()
