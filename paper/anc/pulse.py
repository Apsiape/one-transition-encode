"""Direct three-reading test of one encoded pulse in the clean envelope.
Run with python -I -B pulse.py. The grid engine encloses the answer.
The independent analytic engine is a numerical cross-check only.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import log2
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
N = 256
U = 1<<40
S = U*1024
M = 1<<18
# Integer units of S for logs of prices, U for displacements.
HEIGHT = N*S//8


def series(x):
    # ln x = 2 atanh((x-1)/(x+1)), x in [1,2].
    z = (x-1)/(x+1)
    z2 = z*z
    term = z
    y = Q(0)
    for i in range(20):
        y += term/(2*i+1)
        term *= z2
    return 2*y, 2*y+2*term/(41*(1-z2))


LN2 = series(Q(2))


def negative_log_grid(j):
    x = Q(j,M)
    shift = 0
    while x < 1:
        x *= 2
        shift += 1
    l,r = series(x)
    bot = shift-r/LN2[0]
    top = shift-l/LN2[1]
    assert (top-bot)*S < 1
    return (S*bot).__floor__()


def stationary(alpha):
    # Analytic engine. For each of three measurements maximize separately
    # on the two affine pieces as a function of log distance u.
    k = 1/1024
    result = []
    for slope in [-k,0,k]:
        a = alpha-slope
        u = log2(1+1/a)
        result.append((u,log2(1-2**(-u))-a*u))
    return result


def analytic(r,coeff,alpha):
    ans = []
    for left,right,height in ((0,1,0),(1,-1,32),(-1,0,0)):
        x,m = coeff[left+1]
        y,n = coeff[right+1]
        v = -1000
        if x <= -r:
            v = m+left*r/1024
        if y >= -r:
            v = max(v,n+right*r/1024)
        if -2 <= r <= -1:
            v = max(v,log2(1-2**r)+alpha*r)
        ans.append(v+height)
    return (ans[1]-(ans[0]+ans[2])/2)/256


def grid(shift,data):
    # Independent search in the original ratio m=f(d)/x. Every m on
    # the grid is tried, including both sides of each possible join.
    # Store twice the answer in S*256 units. No float operations here.
    l0 = l1 = l2 = -100*S
    for base,u in data:
        rel = shift+u
        if rel >= 0:
            v = base+rel
            if v > l0:
                l0 = v
            if base > l2:
                l2 = base
            v = base-rel
        else:
            v = base-rel
            if v > l2:
                l2 = v
            if base > l0:
                l0 = base
            v = base+rel
        if v > l1:
            l1 = v
    return 2*(l1+HEIGHT)-l0-l2


def main():
    start = monotonic()
    costs = []
    for j in range(26*M//100, (27*M+99)//100+1):
        costs.append((negative_log_grid(j),negative_log_grid(M-j)))
    # All integer shifts in the calibration interval plus a dense
    # fractional grid where multiple extrema can occur.
    shifts = [i*U for i in range(-2048,2049)]
    shifts += [i*(U//4096) for i in range(-8191,-4096)]
    assert len(shifts)==len(set(shifts))==8192
    slopes = [0]+[j for k in range(192,0,-1) for j in (-k,k)]
    den = 2*S*N
    # For m in [0.26-1/M,0.27+1/M] the log objective is
    # 6-Lipschitz, including a kink. Error per value <= 6/M+8/S.
    # A pulse-free log reading is affine, so its noiseless statistic is 0.
    error = 4*(6*(S//M)+8)
    noise = den//128  # independent absolute log errors <= 1 at each read
    high = -den
    low = den
    largest = 0
    samples = 0
    for j in slopes:
        slope = Q(9,25)+Q(j,262144)
        assert Q(24,67)<slope-Q(1,1024)<slope+Q(1,1024)<Q(4,11)
        a,b = slope.numerator,slope.denominator
        data = [(-l-a*u//b,u//1024) for u,l in costs]
        table = stationary(float(slope))
        for shift in shifts:
            value = grid(shift,data)
            check = analytic(shift/U,table,float(slope))
            discrepancy = abs(value/den-check)
            assert discrepancy <= error/den, (j,shift,check,value/den)
            largest = max(largest,discrepancy)
            low = min(low,value)
            high = max(high,value)
            samples += 1
        assert low-error-noise > 3*den//32 and noise < den//32
        result = dict(complete=(samples==len(slopes)*len(shifts)),
                      pulses=samples, slopes=samples//len(shifts),
                      shifts_per_slope=len(shifts), price_ratios=len(costs),
                      integer_denominator=den,
                      one_lower_numerator=low-error-noise,
                      one_upper_numerator=high+error+noise,
                      zero_abs_upper_numerator=noise,
                      grid_error_numerator=error,
                      largest_analytic_discrepancy=largest,
                      agreement=True, wall_seconds=round(monotonic()-start,2))
        OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
