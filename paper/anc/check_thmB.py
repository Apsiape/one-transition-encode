"""End-to-end numerical check of the Theorem B construction (Section 2.4).

Build R from eq. (8) with constant l_n = alpha, a periodic triangular path
A = u_c (c = 0.4), clip to [a-1, b-1]; set f(2^{R(y)}) = 2^{-y}, F = D f and
L(y) = log2 F(2^{-y}).  On each linear piece of R the objective
log2(1-2^-u) - R(y+u) is concave in u, so the supremum is exact per piece.
Compare Y_z(v) (eq. 1) with J(Delta A)(v), and L(z+1)-L(z) with -q.
Run: python -I -B check_thmB.py
"""
import numpy as np

alpha = 0.5           # q = 1.5
a, b = 1.3, 1.8       # clip slopes of R to [a-1, b-1]
cval = 0.4

def tri(x):
    return 2*cval*np.abs(x - np.round(x))

def build_R(nmax, gamma, path):
    # Work in chunks so that large scales fit in modest memory.
    R = np.empty(nmax+1)
    R[0] = 0.0
    for start in range(0, nmax, 65536):
        end = min(nmax, start+65536)
        n = np.arange(start, end, dtype=float)
        U = 1.5*n**(2/3)
        U1 = 1.5*(n+1)**(2/3)
        w = np.where(n > 0, n**gamma, 0.0)
        inc = np.clip(alpha - w*(path(U1) - path(U)), a-1, b-1)
        R[start+1:end+1] = R[start] + np.cumsum(inc)
    return R, np.diff(R)

def L_of(y, R, inc):
    # max over u>0 of log2(1-2^-u) - R(y+u); pieces [k,k+1] with slope inc[k]
    best = -np.inf
    k0 = int(np.floor(y))
    # Beyond u=3 the log term has derivative <= 1/7 < a-1.
    for k in range(k0, k0+6):
        lo = max(k - y, 1e-12)
        hi = k + 1 - y
        if hi <= lo:
            continue
        s = inc[k]
        u = np.log2((1+s)/s)
        u = min(max(u, lo), hi)
        val = np.log2(1 - 2.0**(-u)) - (R[k] + s*(y + u - k))
        best = max(best, val)
    return -y + best

def Y(z, v, R, inc, gamma):
    h = z**(1/3)
    w = z**gamma
    L0 = L_of(z, R, inc)
    L1 = L_of(z + h, R, inc)
    Lv = L_of(z + h*v, R, inc)
    return (Lv - L0 - v*(L1 - L0))/w

def expected(theta, v, path):
    # J S_theta A, using the exact periodic path
    return (path(theta+v) - path(theta)) - v*(path(theta+1) - path(theta))

for gamma in (1/6, 0.0):
    for M in (3000, 30000, 100000):
        z = (2*M/3)**1.5
        nmax = int(z + 3*z**(1/3) + 20)
        R, inc = build_R(nmax, gamma, tri)
        rows = []
        for frac in (0.0, 0.3):
            zz = (2*(M+frac)/3)**1.5
            for v in (0.25, 0.5, 0.75, 1.5, -0.5):
                got = Y(zz, v, R, inc, gamma)
                exp = expected(M+frac, v, tri)
                rows.append((frac, v, float(got), float(exp)))
        maxerr = max(abs(r[2]-r[3]) for r in rows)
        rv = L_of(z+1, R, inc) - L_of(z, R, inc)
        print(f'gamma={gamma:.4f} M={M} z={z:.3e} max|Y-JdA|={maxerr:.4f}  '
              f'L(z+1)-L(z)={rv:.5f} (target {-(1+alpha)})')
        if M == 100000:
            assert maxerr < 0.011 and abs(rv+1+alpha) < 0.14
            for r in rows:
                print('   theta_frac, v, Y, expected:', r)
