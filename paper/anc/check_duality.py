"""Independent numerical checks of the spacing duality in Section 2.2.

Checks (all numerical, float64 with dense grids):
  1. E(T_1 P)(d) = 2 G(2^l d), l = -1 - log2 P(1/2)      (exact identity)
  2. D E P = P for convex P with corners                  (eq. 6)
  3. c x/R <= D f(x) <= x/R, c=(1-2^-p_-)/2, f(R)=x        (eq. 7)
  4. Dilation bounds of D f from the cost bounds (eq. 5)
  5. L_p = p (p+1)^(-1-1/p) for f(d)=d^-p                  (eq. 10)
Run: python -I -B check_duality.py
"""
import numpy as np

rng = np.random.default_rng(12345)
a, b = 1.4, 2.3
pm, pp = 1/(b-1), 1/(a-1)

# A convex P in X_{a,b} with corners: take a maximum of convex powers.
def make_P():
    qs = rng.uniform(a, b, size=4)
    cs = rng.uniform(0.5, 2.0, size=4)
    def P(y):
        y = np.asarray(y, dtype=float)
        v = np.max([c*y**q for c, q in zip(cs, qs)], axis=0)
        return v
    n = P(1.0)
    return (lambda y: P(y)/n), qs

ys = np.exp(np.linspace(np.log(1e-6), np.log(1e6), 20001))

def E(P, d):
    # sup_y { y - d P(y) } on a fine grid plus local refinement
    vals = ys - d*P(ys)
    i = int(np.argmax(vals))
    lo, hi = ys[max(i-2, 0)], ys[min(i+2, len(ys)-1)]
    yy = np.linspace(lo, hi, 2001)
    return float(np.max(yy - d*P(yy)))

ds = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 1201))

def D_from_E(Evals, x):
    return float(np.max((x - Evals)/ds))

worst = {}
for trial in range(5):
    P, qs = make_P()
    # check X_{a,b} dilation bounds numerically (pieces have powers in [a,b])
    lam = 3.0
    r = P(lam*ys[1000:-1000:997])/P(ys[1000:-1000:997])
    assert np.all(r >= lam**a*(1-1e-9)) and np.all(r <= lam**b*(1+1e-9))
    # 1. shift identity
    l = -1 - np.log2(P(0.5))
    T1P = lambda y: P(y/2)/P(0.5)
    err1 = max(abs(E(T1P, d) - 2*E(P, 2**l*d))/E(T1P, d) for d in [0.05, 0.3, 1, 4, 20])
    # 2. D E P = P
    Evals = np.array([E(P, d) for d in ds])
    xs = [0.02, 0.1, 0.5, 1.0, 2.0]
    err2 = max(abs(D_from_E(Evals, x) - P(x))/P(x) for x in xs)
    # 5. eq (5) for G = E P
    G = lambda d: E(P, d)
    lamc = 2.5
    ok5 = all(lamc**(-pp)*(1-1e-6) <= G(lamc*d)/G(d) <= lamc**(-pm)*(1+1e-6)
              for d in [0.01, 0.1, 1, 10])
    worst[trial] = (err1, err2, ok5)
print('shift identity / duality / cost bounds per trial:', worst)

# 3,4. eq (7) and dilation bounds for D f with a cost obeying (5)
def make_f():
    # log f piecewise linear in log d with slopes in [-pp,-pm], f(1)=1
    knots = np.linspace(-40, 40, 161)
    slopes = rng.uniform(pm, pp, size=len(knots)-1)
    vals = np.concatenate([[0], -np.cumsum(slopes*np.diff(knots))])
    vals -= np.interp(0.0, knots, vals)
    return lambda d: np.exp(np.interp(np.log(d), knots, vals))

dgrid = np.exp(np.linspace(-38, 38, 200001))
c = (1 - 2**(-pm))/2
bad7 = 0; bad_dil = 0; checks = 0
for trial in range(5):
    f = make_f()
    fv = f(dgrid)
    def Df(x):
        return float(np.max((x - fv)/dgrid))
    for x in [1e-6, 1e-4, 1e-2, 0.3]:
        # R with f(R) = x (f decreasing)
        i = int(np.searchsorted(-fv, -x))
        R = dgrid[i]
        v = Df(x)
        checks += 1
        if not (c*x/R*(1-1e-3) <= v <= x/R*(1+1e-3)):
            bad7 += 1
        for lam in [1.7, 4.0]:
            w = Df(lam*x)/v
            if not (lam**a*(1-1e-3) <= w <= lam**b*(1+1e-3)):
                bad_dil += 1
print('eq (7) violations:', bad7, 'of', checks, '; dilation violations:', bad_dil)

# 5. L_p
for p in [0.6, 1.0, 2.75, 3.3]:
    vv = np.linspace(1.0001, 50, 2000001)
    num = np.max((1 - vv**(-p))/vv)
    Lp = p*(p+1)**(-1-1/p)
    print('p', p, 'numeric', num, 'formula', Lp, 'argmax', vv[np.argmax((1 - vv**(-p))/vv)], (p+1)**(1/p))
    assert abs(num-Lp) < 1e-7
assert bad7 == bad_dil == 0
assert all(a1 < 1e-5 and a2 < 1e-4 and ok for a1, a2, ok in worst.values())
