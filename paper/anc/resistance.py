"""Infinite-comb effective resistance for a nonlinear speed table.
Run with python -I -B resistance.py. Exact coefficients, rigorous tail.
A works modulo translations, B on localized masks with a separate flux law.
"""
from fractions import Fraction as Q
from math import comb, lcm
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
DEPTH = 9
# Sites are (column,height), spine edges to the right. Spectator above
# the left endpoint. Tree has infinite spine in both directions.
# D is the exchange form on high products after eliminating edge variables.
# The weight C on a k-set is k-1. Compute moments at b=(1/2)(01 - 11),
# meaning a spectator at (0,1) together with (0,0) or (1,0).
FACTOR = 4*lcm(*range(1,DEPTH+2))


def canonical(coords):
    x0 = min(x for x,y in coords)
    return tuple(sorted((x-x0,y) for x,y in coords))


def shifted(a):
    # A: iterate (9I-C^-1 D) with an integer scaling. Exchange moves
    # every occupied endpoint. Multiplication toggles its spectator.
    out = {}
    def add(key,value):
        s = canonical(key)
        out[s] = out.get(s,0)+value
    for state,w in a.items():
        if not w:
            continue
        S = set(state)
        k = len(S)
        out[state] = out.get(state,0)+9*w*(k-1)
        for x,y in state:
            candidates = [(x,y+1)]
            if y:
                candidates.append((x,y-1))
            else:
                candidates.extend([(x-1,0),(x+1,0)])
            for dest in candidates:
                if dest in S:
                    continue
                alt = S ^ {(x,y),dest}
                out[state] -= w
                add(alt,w)
                if dest[0] == x:
                    continue
                h = (min(x,dest[0]),1)
                if k == 2 and h in S:
                    # Eliminate the linear difference by a Schur complement.
                    out[state] += w//4
                    add(alt,-w//4)
                else:
                    add(S^{h},-w//2)
                    add(alt^{h},w//2)
    return {s:v*(FACTOR//(len(s)-1)) for s,v in out.items() if v}


def weighted(a,b):
    return sum((len(s)-1)*x*b.get(s,0) for s,x in a.items())


def moments_a():
    x = {((0,0),(0,1)):4, ((0,1),(1,0)):-4}
    values = [Q(weighted(x,x),64)]
    sizes = [len(x)]
    den = 64
    for _ in range(DEPTH):
        assert len(x)<300000
        y = shifted(x)
        den *= FACTOR
        values.append(Q(weighted(x,y),den))
        den *= FACTOR
        values.append(Q(weighted(y,y),den))
        x = y
        sizes.append(len(x))
    return values,sizes


# B: no translation identification during propagation. Direct bit sets
# in a window wider and taller than any path of the tested length.
SIDE = 2*DEPTH+7
OFFSET = DEPTH+2
ROW = (1<<SIDE)-1


def edges(mask):
    while mask:
        bit = mask & -mask
        i = bit.bit_length()-1
        yield (bit,bit<<SIDE,0)
        if i >= SIDE:
            yield (bit>>SIDE,bit,0)
        else:
            assert 0<i<SIDE-1
            yield (bit>>1,bit,(bit>>1)<<SIDE)
            yield (bit,bit<<1,bit<<SIDE)
        mask -= bit


def fluxes(a):
    # For each edge and fixed exterior, compute the joint difference
    # of the two values with/without the spectator. In this basis the
    # coefficient matrix is [[1,1/2],[1/2,1]]. In the sector with empty
    # exterior only the second entry survives, at coefficient 3/4.
    out = {}
    for mask in a:
        for l,r,h in edges(mask):
            if (mask&l and mask&r):
                continue
            rem = mask & ~(l|r|h)
            lo,hi = rem|l,rem|r
            altlo,althi = lo|h,hi|h
            # Visit a fiber only from the first actually present state.
            for head in (lo,hi,altlo,althi):
                if head in a:
                    break
            if head != mask:
                continue
            x = a.get(lo,0)-a.get(hi,0)
            y = a.get(altlo,0)-a.get(althi,0)
            u = x+(y//2 if h else 0)
            v = y+x//2 if rem else 3*y//4
            if rem:
                out[lo] = out.get(lo,0)+u
                out[hi] = out.get(hi,0)-u
            if h:
                out[altlo] = out.get(altlo,0)+v
                out[althi] = out.get(althi,0)-v
    return {s:n*(FACTOR//(s.bit_count()-1)) for s,n in out.items() if n}


def compress(a):
    # Per-site scalar products by summing all overlaps of translates.
    out = {}
    for mask,value in a.items():
        t = mask
        code = 0
        while t:
            code |= t&ROW
            t >>= SIDE
        left = (code&-code).bit_length()-1
        key = mask>>left
        out[key] = out.get(key,0)+value
    return out


def scalar(a,b):
    return sum((k.bit_count()-1)*x*b.get(k,0) for k,x in a.items())


def moments_b():
    s = 1<<OFFSET
    x = {s|(s<<SIDE):4, (s<<1)|(s<<SIDE):-4}
    sizes = [len(x)]
    values = [Q(1,2)]
    a = compress(x)
    for j in range(DEPTH):
        assert len(x)<500000
        x = fluxes(x)
        b = compress(x)
        values.append(Q(scalar(a,b),64*FACTOR**(2*j+1)))
        values.append(Q(scalar(b,b),64*FACTOR**(2*j+2)))
        a = b
        sizes.append(len(x))
    return values,sizes


def main():
    start = monotonic()
    a,sizes = moments_a()
    b,counts = moments_b()
    for j,moment in enumerate(a):
        assert moment == sum(comb(j,i)*9**(j-i)*(-1)**i*b[i]
                              for i in range(j+1)),j
        assert abs(moment) <= Q(9**j,2)
    middle = 1+sum(value/41**(i+1) for i,value in enumerate(a))
    error = Q(1,64)*Q(9,41)**len(a)
    assert middle-error > 1 and middle+error < Q(4,3)
    report = dict(complete=True, agreement=True, depth=DEPTH,
                  powers=len(a), shifted=[str(x) for x in a],
                  direct=[str(x) for x in b], translation_classes=sizes,
                  localized_supports=counts, refresh=32,
                  interval=[str(middle-error),str(middle+error)],
                  outward_in_units_1e_15=[((middle-error)*10**15).__floor__(),
                                          ((middle+error)*10**15).__ceil__()],
                  wall_seconds=round(monotonic()-start,2))
    OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['localized_supports'], report['outward_in_units_1e_15'],report['wall_seconds'])


if __name__ == '__main__':
    main()
