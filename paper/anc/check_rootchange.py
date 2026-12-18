"""Additional six-spin checks for Sections 5.1 and 5.5.

On a 6-site graph with swap-invariant, spectator-dependent exchange rates,
fair bits and uniform refresh lambda:
  Resolvent bound: <e_o,(s+C Lap)^-1 e_o>  <=  G(s)  <=  <e_o,(s+c Lap)^-1 e_o>
  root refresh change eps:  G_eps = G_*/(1+eps G_*)  with G_* using A+eps Q_o,
  versus the naive G/(1+eps G) (incorrect in general).
Everything in the Walsh (product) basis; float64 linear algebra.
Run: python -I -B check_rootchange.py
"""
import itertools
import numpy as np

n = 6
# edges (i, j, spectator k); exchange rate on (i,j) = 2 + w*sigma_k
EDGES = [(0, 1, 2), (1, 2, 3), (2, 3, 4), (1, 4, 5), (4, 5, 0)]
configs = list(itertools.product((-1, 1), repeat=n))
idx = {x: i for i, x in enumerate(configs)}
masks = list(range(1, 2**n))          # mean-zero Walsh characters

def walsh(mask, x):
    v = 1
    for i in range(n):
        if mask >> i & 1:
            v *= x[i]
    return v

W = np.array([[walsh(m, x) for x in configs] for m in masks], float) / np.sqrt(2**n)

def generator(ws, lam, root_extra=0.0):
    G = np.zeros((2**n, 2**n))
    for x in configs:
        i = idx[x]
        for (a, b, k), w in zip(EDGES, ws):
            if x[a] != x[b]:
                y = list(x); y[a], y[b] = x[b], x[a]
                rate = 2 + w*x[k]
                G[i, idx[tuple(y)]] += rate
                G[i, i] -= rate
        for s in range(n):
            y = list(x); y[s] = -x[s]
            r = lam + (root_extra if s == 0 else 0.0)
            # refresh: f -> E_s f at rate r  ==  r/2 (f(y)-f(x))
            G[i, idx[tuple(y)]] += r/2
            G[i, i] -= r/2
    return G

def A_matrix(ws, lam, root_extra=0.0):
    Lg = generator(ws, lam, root_extra)
    # operator on functions; in orthonormal Walsh coords (rows = masks)
    M = -W @ Lg @ W.T
    return M - lam*np.eye(len(masks))   # A = -L - lam I on mean-zero

e0 = np.zeros(len(masks)); e0[masks.index(1)] = 1.0
lin = [masks.index(1 << i) for i in range(n)]
Lap = np.zeros((n, n))
for a, b, _ in EDGES:
    Lap[a, a] += 1; Lap[b, b] += 1; Lap[a, b] -= 1; Lap[b, a] -= 1
Qo = np.diag([1.0 if (m & 1) and bin(m).count('1') >= 2 else 0.0 for m in masks])
Pi = np.outer(e0, e0)

rng = np.random.default_rng(3)
viol17 = 0; cases = 0; naive_wrong = 0; max_formula_err = 0.0
for trial in range(200):
    ws = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=len(EDGES))
    lam = float(rng.choice([0.5, 1.0, 2.0]))
    c, C = 2 - max(abs(ws)), 2 + max(abs(ws))
    A = A_matrix(ws, lam)
    assert np.allclose(A, A.T, atol=1e-10)
    for s in (0.01, 0.1, 1.0):
        G = e0 @ np.linalg.solve(s*np.eye(len(masks)) + A, e0)
        up = np.linalg.solve(s*np.eye(n) + c*Lap, np.eye(n)[0])[0]
        lo = np.linalg.solve(s*np.eye(n) + C*Lap, np.eye(n)[0])[0]
        cases += 1
        if not (lo - 1e-12 <= G <= up + 1e-12):
            viol17 += 1
        for eps in (0.3, -0.2):
            Aeps = A_matrix(ws, lam, root_extra=eps)
            assert np.allclose(Aeps, A + eps*(Pi + Qo), atol=1e-10)
            direct = e0 @ np.linalg.solve(s*np.eye(len(masks)) + Aeps, e0)
            Gs = e0 @ np.linalg.solve(s*np.eye(len(masks)) + A + eps*Qo, e0)
            formula = Gs/(1 + eps*Gs)
            naive = G/(1 + eps*G)
            max_formula_err = max(max_formula_err, abs(direct - formula)/abs(direct))
            if abs(direct - naive) > 1e-9*abs(direct):
                naive_wrong += 1
print('Resolvent sandwich violations:', viol17, 'of', cases)
print('max rel error of G_eps = G_*/(1+eps G_*):', max_formula_err)
print('naive G/(1+eps G) differs from direct in', naive_wrong, 'of', 2*cases, 'cases')
assert viol17 == 0 and cases == 600
assert max_formula_err < 1e-10 and 0 < naive_wrong <= 2*cases
