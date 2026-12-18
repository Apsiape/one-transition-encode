"""Independent LP check of the shared-defect duality, Section 7.1.

Primal: maximise sum t_d w_d - sum_k y_k - M e  over w>=0, e>=0, y>=0,
        y_k >= sum_{d in I_k} c_d w_d - e,  sum d w_d <= 1.
Claimed value: inf{P>=0 : P >= max (t_d-c_d)/d and
                 sum_k max_{d in I_k} (t_d - P d)_+ / c_d <= M}.
Run: python -I -B check_budget.py
"""
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(7)

def primal(ds, ts, cs, groups, M):
    nd, ng = len(ds), max(groups)+1
    nv = nd + 1 + ng          # w, e, y
    obj = np.zeros(nv)
    obj[:nd] = -ts
    obj[nd] = M
    obj[nd+1:] = 1.0
    A, bvec = [], []
    for k in range(ng):
        row = np.zeros(nv)
        for i in range(nd):
            if groups[i] == k:
                row[i] = cs[i]
        row[nd] = -1.0
        row[nd+1+k] = -1.0
        A.append(row); bvec.append(0.0)
    row = np.zeros(nv); row[:nd] = ds
    A.append(row); bvec.append(1.0)
    res = linprog(obj, A_ub=np.array(A), b_ub=np.array(bvec),
                  bounds=[(0, None)]*nv, method='highs')
    assert res.status == 0
    return -res.fun

def threshold(ds, ts, cs, groups, M):
    ng = max(groups)+1
    def ok(P):
        if P < max((t-c)/d for d, t, c in zip(ds, ts, cs)) - 1e-15:
            return False
        tot = 0.0
        for k in range(ng):
            vals = [max(t - P*d, 0.0)/c for d, t, c, g in zip(ds, ts, cs, groups) if g == k]
            tot += max(vals) if vals else 0.0
        return tot <= M + 1e-15
    lo, hi = 0.0, 100.0
    if ok(0.0):
        return 0.0
    for _ in range(200):
        mid = (lo+hi)/2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi

worst = 0.0
for trial in range(3000):
    nd = int(rng.integers(1, 9))
    ds = rng.uniform(0.2, 5.0, nd)
    ts = rng.uniform(-1.0, 3.0, nd)
    cs = rng.uniform(0.05, 3.0, nd)
    groups = list(rng.integers(0, int(rng.integers(1, nd+1)), nd))
    # relabel groups to 0..ng-1
    lab = {g: i for i, g in enumerate(sorted(set(groups)))}
    groups = [lab[g] for g in groups]
    M = float(rng.choice([0.0, rng.uniform(0, 4)]))
    p = primal(ds, ts, cs, groups, M)
    q = threshold(ds, ts, cs, groups, M)
    worst = max(worst, abs(p-q))
print('max |LP value - claimed threshold| over 3000 random instances:', worst)
assert worst < 1e-7
