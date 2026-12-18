"""Exact finite check of the price of one shared defect.

Run with python -I -B defect.py. All non-timing outputs are exact.
A uses a dyadic floor and a dual budget at every slope change.
B uses integer Newton iteration, a support hull, and exhaustive primal
vertices with an arbitrary nonempty subset of groups. No external solver.
"""
import hashlib
import json
from fractions import Fraction
from math import prod
from pathlib import Path
from time import monotonic

TARGET = Path(__file__).with_suffix('.run.json')


def dual(word):
    # Successive log slopes are 66/24 or 67/24.  Find floor(2^48 c).
    ds = [j << k for k in range(6) for j in (4, 5, 6)]
    num, den = 1 << (48*24), 1
    costs = [1 << 48]
    for i, (left, right) in enumerate(zip(ds, ds[1:])):
        p = 66 + ((word >> i) & 1)
        num *= left ** p
        den *= right ** p
        want = num // den
        lo, hi = 0, costs[-1]+1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if mid**24 <= want:
                lo = mid
            else:
                hi = mid
        assert 0 < lo < costs[-1]
        costs.append(lo)

    # Clean envelope, from its horizontal piece to the highest slope.
    # Require that no points are skipped, checking every line by substitution.
    switches = [(costs[-1], 0, 1)]
    for i in range(len(ds)-2, -1, -1):
        p = costs[i]-costs[i+1]
        r = ds[i+1]-ds[i]
        t = costs[i]*r + ds[i]*p
        assert switches[-1][0]*r < switches[-1][2]*t
        switches.append((t,p,r))
    result = {}
    for t,p,r in switches:
        total = Fraction(0)
        for k in range(0,18,3):
            a,b = 0,1
            for j in range(k,k+3):
                gain, price = t-p*ds[j], costs[j]*r
                assert gain <= price
                if gain*b > a*price:
                    a,b = gain,price
            total += Fraction(a,b)
        result[Fraction(t,r)] = (Fraction(p,r), total)
    return costs, result


def primal(word):
    # Split off the telescoping 66 contribution. Floor the remaining root
    # by Newton iteration starting from a strict bit-length upper bound.
    distances = []
    d = 4
    while d <= 128:
        distances.extend([d, d+d//4, d+d//2])
        d *= 2
    prices = []
    xnum, xden = 1, 1
    for j,d in enumerate(distances):
        if j and word & (1 << (j-1)):
            xnum *= distances[j-1]
            xden *= d
        z = (2**(48*24+132)*xnum)//(d**66*xden)
        a = 1 << ((z.bit_length()+23)//24)
        while True:
            nxt = (23*a + z//(a**23))//24
            if nxt >= a:
                break
            a = nxt
        assert a**24 <= z < (a+1)**24
        prices.append(a)

    # Sweep the lower convex hull in (distance, cost); no convexity promise.
    hull = []
    for d,c in zip(distances,prices):
        while len(hull) >= 2:
            x,y = hull[-2]
            u,v = hull[-1]
            if (v-y)*(d-u) < (c-v)*(u-x):
                break
            hull.pop()
        hull.append((d,c))
    changes = [(prices[-1],0,1)]
    for (x,y),(u,v) in zip(hull,hull[1:]):
        changes.append((u*y-x*v,y-v,u-x))

    # At defect e = common, one active vertex in a chosen group can
    # carry common/c copies of any one gap, with all its cost erased.
    # Keep the total count and total length before normalization.
    common = prod(prices)
    counts = [(0,0)]
    for group in range(6):
        old = counts[:]
        for i in range(group*3,group*3+3):
            count = common//prices[i]
            length = count*distances[i]
            counts.extend((n+count, size+length) for n,size in old)
    del counts[0]
    assert len(counts) == 4095
    result = {}
    for t,p,r in changes:
        best = 0
        for n,size in counts:
            score = t*n-p*size
            if score > best:
                best = score
        result[Fraction(t,r)] = (Fraction(p,r), Fraction(best,r*common))
    return prices, result


def main():
    start = monotonic()
    digest = hashlib.sha256()
    record = Fraction(-1)
    winners = 0
    N = 1 << 17
    for i in range(N):
        # Put both endpoint histories early in the check.
        word = i//2 if not i%2 else N-1-i//2
        ca, da = dual(word)
        cb, db = primal(word)
        assert ca == cb and da == db and len(da) == 18, (word, ca, cb, da, db)
        digest.update(str((word,ca,sorted(da.items()))).encode('ascii'))
        for t,(p,k) in da.items():
            if k > record:
                record = k
                example = dict(word_low_bit_first=format(word,'017b')[::-1],
                               t=str(t), clean_return=str(p), prices=ca)
                winners = 1
            elif k == record:
                winners += 1
        done = i+1
        if done in (16,128) or done%1024 == 0:
            result = dict(complete=(done==N), histories=done, total=N,
                          gap_lengths=[j<<k for k in range(6) for j in (4,5,6)],
                          consecutive_group_size=3, price_units='2^-48',
                          slopes=['66/24','67/24'], crossovers=done*18,
                          vertices_per_crossover=4095,
                          max_budget=str(record), max_budget_floor_at_1e12=(record*10**12).__floor__(),
                          first_witness=example, maximizing_switches=winners,
                          agreement=True, sha256=digest.hexdigest(),
                          wall_seconds=round(monotonic()-start,2))
            TARGET.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
