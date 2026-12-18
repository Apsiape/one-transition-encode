"""Weak signed changes of refresh. Run with python -I -B patch.py.
Engine A uses configurations and bordered Bareiss determinants.
Engine B uses Walsh products with positive row rescaling and a Schur
complement. Both compare the inertia and the actual probe resolvent.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
EDGES = ((0,1,2),(1,2,3),(1,3,0),(3,4,1))
T = 2**30
DEN = 256
SIGNS = list(product((-1,1),repeat=5))
INDEX = {v:i for i,v in enumerate(SIGNS)}


def configurations(c,changes):
    # Matrix is 2T times the shifted operator. Entries of 512 times
    # the operator without 1/T are integers. A principal pivot cannot
    # vanish since -512/T is a nonintegral rational.
    table = [[0]*33 for _ in range(33)]
    for i,x in enumerate(SIGNS):
        r = table[i]
        r[i] = 2-2*T
        for k,change in enumerate(changes):
            y = x[:k]+(-x[k],)+x[k+1:]
            a = T+change*(T//DEN)
            r[i] += a
            r[INDEX[y]] -= a
        for weight,(a,b,j) in zip(c,EDGES):
            if x[a] != x[b]:
                y = list(x)
                y[a],y[b] = x[b],x[a]
                delta = 2*T*(2+weight*x[j])
                r[i] += delta
                r[INDEX[tuple(y)]] -= delta
        f = sum(a*b for a,b in zip(changes,x)) if sum(changes) else x[0]
        r[32] = table[32][i] = f
    last = 1
    neg = -1 # remove constant sector
    for k in range(32):
        row = table[k]
        p = row[k]
        assert p
        neg += int((p>0) != (last>0))
        for i in range(k+1,33):
            d = table[i]
            val = row[i]
            for j in range(i,33):
                d[j] = (d[j]*p-val*row[j])//last
        last = p
    return neg,Fraction(-2*T*table[32][32],32*last)


def products(c,changes):
    # Generate the Walsh matrix by mapping each unordered swapped
    # pair to a squared difference. Spectator signs toggle a third bit.
    f = changes if sum(changes) != 0 else (1,0,0,0,0)
    mat = {i:{} for i in range(32)}
    for m in range(1,32):
        diag = -T+1
        for i in range(5):
            if m & (1<<i):
                diag += T+(T//DEN)*changes[i]
        mat[m][m] = diag
    for i,coeff in enumerate(f):
        if coeff:
            mat[0][1<<i] = mat[1<<i][0] = coeff
    for w,(a,b,k) in zip(c,EDGES):
        for m in range(1,32):
            if not m&(1<<a) or m&(1<<b):
                continue
            n = m^(1<<a)^(1<<b)
            for row,col,j in ((m,m,1),(n,n,1),(n,m,-1),(m,n,-1)):
                d = mat[row]
                d[col] = d.get(col,0)+j*2*T
                if w:
                    u = col^(1<<k)
                    d[u] = d.get(u,0)+j*w*T
    # Each pivot eliminates its coordinate from every remaining row.
    # All scaling factors are positive. Track the scale on the border.
    scale = 1
    negative = 0
    for i in sorted(range(1,32),key=lambda x:(-x.bit_count(),-x)):
        r = mat.pop(i)
        p = r.pop(i)
        assert p
        negative += int(p<0)
        for m in r:
            row = mat[m]
            v = row.pop(i)
            g = gcd(v,p)
            a,b = abs(p)//g,(v if p>0 else -v)//g
            for k in row:
                row[k] *= a
            for k,value in r.items():
                z = row.get(k,0)-b*value
                if z:
                    row[k] = z
                else:
                    row.pop(k,None)
            common = gcd(*row.values())
            if not m:
                scale *= a
                common = gcd(common,scale)
                scale //= common
            assert common
            if common > 1:
                for k in row:
                    row[k] //= common
    return negative,Fraction(-T*mat[0][0],scale)


def main():
    start = monotonic()
    digest = sha256()
    report = dict(complete=False, edges=EDGES, time=T, refresh_unit='1/256',
                  total_positive=0,total_zero=0,total_negative=0,
                  mixed_positive=0, comparisons=0, agreement=True)
    tables = list(product((-1,0,1),repeat=4))
    for j,c in enumerate(tables):
        for change in product((-1,0,1),repeat=5):
            if not any(change):
                continue
            n,g = configurations(c,change)
            assert (n,g) == products(c,change), (c,change,n,g)
            B = sum(change)
            assert n == int(B<=0), (c,change,n)
            if B>0:
                report['total_positive'] += 1
                report['mixed_positive'] += int(-1 in change)
                slack = Fraction(B,DEN)-g/(DEN*DEN)
                assert 0 < slack <= Fraction(5,T)
            elif B<0:
                report['total_negative'] += 1
            else:
                report['total_zero'] += 1
            report['comparisons'] += 1
            digest.update(repr((c,change,n,g)).encode('ascii'))
        report['verified_tables'] = j+1
        report['complete'] = j+1 == len(tables)
        report['sha256'] = digest.hexdigest()
        report['wall_seconds'] = round(monotonic()-start,2)
        OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
