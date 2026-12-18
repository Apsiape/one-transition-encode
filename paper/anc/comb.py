"""Enclose the infinite-comb root energy r/G(1/t) in two ways.
Run using python -I -B comb.py. Rational directed bounds, no floating math
except wall time. Only the spine up to 12r is traversed; the unknown
continuation is rigorously bracketed in both calculations.
"""
from fractions import Fraction
from math import isqrt
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')


def volume_a(n, periodic):
    if n == 0:
        return 0
    if not periodic:
        return isqrt(n*n*n)
    # Consecutive log slopes 1,2, each for two octaves.
    j = n.bit_length()-1
    return n << (2*(j//4)) if j%4 < 2 else n*n >> (2+2*(j//4))


def reverse(r,periodic):
    # Exact unit resistors reduced in series/parallel with directed rounding.
    t = r*volume_a(r,periodic)
    N = 12*r
    scale = 1<<148
    shunt0,shunt1 = scale//t,(scale+t-1)//t
    sq = scale*scale
    column = [(0,0)]
    lower,upper = 0,scale  # previous edge's input from the unseen tail
    end = volume_a(N,periodic)
    total = end
    for n in range(N,0,-1):
        prev = volume_a(n-1,periodic)
        depth = end-prev
        end = prev
        while len(column) <= depth:
            u,v = column[-1]
            column.append((shunt0+(scale*u)//(scale+u),shunt1+scale-sq//(scale+v)))
        a,b = column[depth]
        lower += a
        upper += b
        if n > 1:
            lower = (scale*lower)//(scale+lower)
            upper = scale-sq//(scale+upper)
    return Fraction(r*lower,scale),Fraction(r*upper,scale),t,total


def heights_b(N,periodic):
    # No log-indexed power formula. Walk the piecewise-linear and quadratic
    # segments via integer first and second differences; or predict the
    # next floor with a secant and certify by an integer square comparison.
    if periodic:
        base = 1
        yield 1
        while base < N:
            unit = 1
            a = base
            while a > 1:
                a //= 16
                unit *= 4
            for _ in range(base,min(4*base,N)):
                yield unit
            rem = 0
            delta = 8*base+1
            for _ in range(4*base,min(16*base,N)):
                step,rem = divmod(rem+delta,4*unit)
                yield step
                delta += 2
            base *= 16
    else:
        value = step = 0
        for n in range(1,N+1):
            test = n**3
            guess = value+step
            while (guess+1)**2 <= test:
                guess += 1
            while guess**2 > test:
                guess -= 1
            step = guess-value
            value = guess
            yield step


def forward(r,periodic):
    # At these knots the volume is a power of two. Derive by period
    # multiplication for the alternating law, exact square for the other.
    if periodic:
        base,mass = 1,1
        while 16*base <= r:
            base *= 16
            mass *= 64
        t = r*mass*(r//base)
    else:
        root = 1
        while root*root < r:
            root *= 2
        assert root*root == r
        t = root**5
    # A vertical chain with h vertices has load 1/t times the sum
    # of its voltages at unit base voltage. Use the first two terms of
    # (I+K/t)^-1 1, bounding the positive remainder with ||K||_infty<=h^2.
    prec = 136
    S = 1<<prec
    direction = [(0,0)]
    a,d,A,D = S,S,S,S
    b,c,B,C = 0,0,0,0
    total = 0
    for h in heights_b(12*r,periodic):
        total += h
        while len(direction) <= h:
            j = len(direction)
            quad = (j-1)*j*(2*j-1)//6
            left = max(0,j*t-quad)
            right = min(j*t*t,left*t+j**5)
            direction.append((S*left//(t*t),(S*right+t**3-1)//(t**3)))
        l,u = direction[h]
        # Append the transfer matrix [[1+y,y],[1,1]] on the right.
        # Store entrywise lower and upper matrices, no cancellation.
        b += (a*l)>>prec
        d += (c*l)>>prec
        a += b
        c += d
        B += (A*u+S-1)>>prec
        D += (C*u+S-1)>>prec
        A += B
        C += D
    # Terminal admittance in [0,infinity], giving b/d and a/c.
    return Fraction(r*b,D),Fraction(r*A,c),t,total


def encode(pair):
    lo,hi = pair
    return [(lo*10**15).__floor__(),(hi*10**15).__ceil__()]


def main():
    start = monotonic()
    report = {'complete':False,'units':'10^-15','quantity':'r/G(1/t)',
              'order':['r','t','shape','vertices_through_12r','reverse','forward','intersection'],
              'rows':[]}
    for j in range(6,27,2):
        for alt in (False,True):
            if j == 26 and not alt:
                continue
            r = 2**j
            l,u,t,count = reverse(r,alt)
            v,w,t2,count2 = forward(r,alt)
            common = [max(l,v),min(u,w)]
            assert 0 < common[0] <= common[1] and (t,count)==(t2,count2)
            report['rows'].append([r,t,'alternating' if alt else 'power',count,
                                   encode((l,u)),encode((v,w)),encode(common)])
            report['complete'] = j == 26
            report['wall_seconds'] = round(monotonic()-start,2)
            OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['rows'][-1], report['wall_seconds'])


if __name__ == '__main__':
    main()
