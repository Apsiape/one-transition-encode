"""Third, independent computation of the moments mu_j in Appendix A.1.

Two-sided comb, infinite teeth; sites (x,h), h>=0. Spine edge (x,0)-(x+1,0)
has speed 1 + sigma_{(x,1)}/2; vertical edges speed 1. Fair spins, refresh 32.
Exchange operator from the Dirichlet form: D g = 1/2 sum_e D_e(c_e D_e g),
D_e g = g - g o (swap e), which is self-adjoint since D_e^* = D_e.
Coupling u_x = U e_x = 1/2 sigma_{(x,1)}(sigma_{(x+1,0)} - sigma_{(x,0)})
derived by expanding the form in Section 6.3 with unweighted higher coefficients.
K = C^{-1}(P_{>=2} D P_{>=2} - U U^*), C = N - I.
mu_j = sum_x <b_x, (9 - K)^j b_0>, b_x = -u_x.
With the supplied or regenerated resistance.run.json, run python -I -B check_resistance.py
"""
from fractions import Fraction as Q
import json
from pathlib import Path

def add(d, k, v):
    if v:
        nv = d.get(k, 0) + v
        if nv:
            d[k] = nv
        else:
            d.pop(k, None)

def edges_touching(S):
    out = set()
    for (x, h) in S:
        out.add(((x, h), (x, h+1), None))
        if h >= 1:
            out.add(((x, h-1), (x, h), None))
        else:
            out.add(((x-1, 0), (x, 0), (x-1, 1)))
            out.add(((x, 0), (x+1, 0), (x, 1)))
    return out

def swap(S, i, j):
    return frozenset(j if s == i else i if s == j else s for s in S)

def De(g, i, j):
    out = {}
    for S, v in g.items():
        add(out, S, v)
        add(out, swap(S, i, j), -v)
    return out

def times_c(g, k):
    if k is None:
        return dict(g)
    out = {}
    for S, v in g.items():
        add(out, S, v)
        add(out, S ^ {k}, v/2)
    return out

def D(g):
    es = set()
    for S in g:
        es |= edges_touching(S)
    out = {}
    for (i, j, k) in es:
        t = De(times_c(De(g, i, j), k), i, j)
        for S, v in t.items():
            add(out, S, v/2)
    return out

def u(x):
    return {frozenset({(x, 1), (x+1, 0)}): Q(1, 2), frozenset({(x, 1), (x, 0)}): Q(-1, 2)}

def inner(f, g):
    return sum(v*g.get(S, 0) for S, v in f.items())

def K(g):
    # g supported on degree >= 2
    Dg = {S: v for S, v in D(g).items() if len(S) >= 2}
    xs = set()
    for S in g:
        for (x, h) in S:
            xs.update((x-1, x))
    for x in xs:
        ux = u(x)
        c = inner(ux, g)
        if c:
            for S, v in ux.items():
                add(Dg, S, -v*c)
    return {S: v/(len(S)-1) for S, v in Dg.items()}

def mu_of(v):
    tot = Q(0)
    for S, val in v.items():
        if len(S) != 2:
            continue
        # b_x = -u_x = 1/2 s(x,0)s(x,1) - 1/2 s(x+1,0)s(x,1)
        a = sorted(S)
        (x1, h1), (x2, h2) = a
        if {h1, h2} == {0, 1}:
            top = a[0] if h1 == 1 else a[1]
            bot = a[1] if h1 == 1 else a[0]
            if bot[0] == top[0]:
                tot += Q(1, 2)*val
            elif bot[0] == top[0] + 1:
                tot += Q(-1, 2)*val
    return tot

b0 = {S: -v for S, v in u(0).items()}
v = dict(b0)
mus = []
for j in range(6):
    mus.append(mu_of(v))
    Kv = K(v)
    nv = {S: 9*val for S, val in v.items()}
    for S, val in Kv.items():
        add(nv, S, -val)
    v = nv
    print('j', j, 'mu_j =', mus[-1], ' support size', len(v), flush=True)

# Use the neighbouring record produced by resistance.py.
record = Path(__file__).with_name('resistance.run.json')
data = json.loads(record.read_text(encoding='utf-8'))
assert data['complete'] and data['agreement']
assert [str(m) for m in mus] == data['shifted'][:6]
print('first six shifted moments agree')
m6 = 1 + sum(mj/Q(41)**(j+1) for j, mj in enumerate(mus))
tail = Q(1, 64)*Q(9, 41)**6
print('m from 6 moments:', float(m6), '+/-', float(tail))
