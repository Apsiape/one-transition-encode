"""Independent value of k_v(1) for v(x) = x^{3/2} (Section 6.2), two ways.

1. Closed form: u'' = c x^al u, u(0)=1, decaying; u = const * sqrt(x) K_nu(beta x^{(al+2)/2}),
   nu = 1/(al+2), beta = 2 sqrt(c)/(al+2); k = -u'(0) = -Gamma(-nu)/Gamma(nu) (beta/2)^{2 nu}.
2. Direct discrete minimisation of int |u'|^2 + int u^2 dv on [0,A] with
   Dirichlet u(A)=0 and a free end. Neither discretization is a certified
   enclosure for the continuous problem.
Also checks the scaling k_v(theta) = k_v(1) theta^{1/(d+1)} for d = 3/2.
Run: python -I -B check_string.py
"""
import mpmath as mp
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

mp.mp.dps = 30
c, al = mp.mpf(3)/2, mp.mpf(1)/2
nu = 1/(al+2)
beta = 2*mp.sqrt(c)/(al+2)
k_closed = -mp.gamma(-nu)/mp.gamma(nu)*(beta/2)**(2*nu)
print('closed form k_v(1) =', mp.nstr(k_closed, 15))

def k_discrete(theta, A, n, free):
    # minimise sum (u_{i+1}-u_i)^2/h + theta * sum u_i^2 m_i with u_0 = 1
    h = A/n
    x = np.linspace(0, A, n+1)
    vcum = x**1.5
    m = np.diff(vcum)            # mass of [x_i, x_{i+1}], put at midpoint-ish
    # lumped masses at nodes: half of each adjacent interval
    mass = np.zeros(n+1)
    mass[:-1] += m/2
    mass[1:] += m/2
    # unknowns u_1..u_n (free) or u_1..u_{n-1} (Dirichlet at A)
    N = n if free else n-1
    main = np.full(N, 2/h) + theta*mass[1:N+1]
    if free:
        main[-1] = 1/h + theta*mass[n]
    off = np.full(N-1, -1/h)
    Mx = diags([off, main, off], [-1, 0, 1], format='csc')
    rhs = np.zeros(N)
    rhs[0] = 1/h
    u = spsolve(Mx, rhs)
    # energy = (1/h)(1-u1)^2 + ... ; at the minimiser, energy = -u'(0) flux = (1-u1)/h + theta*mass0*1
    return (1 - u[0])/h + theta*mass[0]

for theta in (1.0, 2.0):
    lo = k_discrete(theta, 40.0, 400000, True)
    hi = k_discrete(theta, 40.0, 400000, False)
    pred = float(k_closed)*theta**(1/2.5)
    print(f'theta={theta}: discrete free={lo:.10f} dirichlet={hi:.10f} closed*theta^(2/5)={pred:.10f}')
    assert max(abs(lo-pred), abs(hi-pred)) < 1e-6
