"""Condition a finite Poisson process on the number of rings.
Run with python -I -B clocks.py. Exact mark derivative and total probability
of a changed output summed over all adjacent time transpositions.
"""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic
import json

OUT = Path(__file__).with_suffix('.run.json')
STEPS = 48


def forward(j):
    # All configurations as tuples. Push a derivative and, in parallel,
    # an accumulated distribution on pairs differing by one ordering.
    states = list(product((0,1),repeat=5))
    index = {x:i for i,x in enumerate(states)}
    initial = [2**x.count(0) for x in states]
    events = []
    for i in range(5):
        for rule,rate in enumerate((6-j,6+j,2,2,2,2)):
            dest = []
            for x in states:
                a,b,c = x[i-1],x[i],x[(i+1)%5]
                bit = (0,1,a,int(a+b+c>=2),a*c,max(a,c))[rule]
                dest.append(index[x[:i]+(bit,)+x[i+1:]])
            events.append((dest,rate,(-20,20,0,0,0,0)[rule]))
    pairs = []
    for u in range(32):
        row = {}
        for l,p,_ in events:
            for r,q,_ in events:
                a,b = r[l[u]],l[r[u]]
                if a != b:
                    row[a,b] = row.get((a,b),0)+p*q
        pairs.append(row)
    age = initial
    prev = [0]*32
    der = [0]*32
    changed = {}
    out = []
    for n in range(1,STEPS+1):
        nxt = [0]*32
        d = [0]*32
        y = {}
        for shift,rate,slope in events:
            for i,k in enumerate(shift):
                nxt[k] += rate*age[i]
                d[k] += rate*der[i]+slope*age[i]
            for (u,v),mass in changed.items():
                a,b = shift[u],shift[v]
                if a != b:
                    y[a,b] = y.get((a,b),0)+mass*rate
        for i,table in enumerate(pairs):
            for key,mass in table.items():
                y[key] = y.get(key,0)+prev[i]*mass
        prev,age,der,changed = age,nxt,d,y
        assert sum(age) == 3**5*100**n and sum(d)==0
        out.append((sum(d[16:]),sum(mass for (a,b),mass in changed.items()
                                     if states[a][0]!=states[b][0])))
    return out


def backward(j):
    # Bit sets. Compute a law of the prefix by the two preimages at
    # every site. The suffix is a function and a common-noise distance.
    def rewrite(x,mark):
        i,k = divmod(mark,6)
        bit = 1<<i
        l,r = 1<<((i+4)%5),1<<((i+1)%5)
        if k < 2:
            new = bool(k)
        elif k == 2:
            new = bool(l&x)
        elif k == 3:
            new = ((l|r|bit)&x).bit_count() >= 2
        else:
            new = ((l|r)&x).bit_count() >= 6-k
        return (x & ~bit) + (bit if new else 0)

    mult = [6-j,6+j,2,2,2,2]*5
    replacements = [[rewrite(x,m) for x in range(32)] for m in range(30)]
    start = [1<<(5-x.bit_count()) for x in range(32)]
    prefixes = [start]
    for _ in range(STEPS-1):
        prior = prefixes[-1]
        z = [0]*32
        for y in range(32):
            for i in range(5):
                bit = 1<<i
                adj = (1<<((i-1)%5))|(1<<((i+1)%5))
                q = (y&adj).bit_count()
                left = int(bool(y & (1<<((i-1)%5))))
                for x in (y&~bit,y|bit):
                    prob = 6+j+2*(left+int(q+int(bool(x&bit))>=2)+q)
                    z[y] += prior[x]*(prob if y&bit else 20-prob)
        prefixes.append(z)
    pay = [x&1 for x in range(32)]
    dist = [int((x^y)&1) for x in range(32) for y in range(32)]
    pulls = [[32*a+b for a in p for b in p] for p in replacements]
    # A transposition before the suffix. Store only unordered unequal
    # output pairs. The suffix discrepancy is symmetric.
    swapped = []
    for x in range(32):
        ways = {}
        for a in range(30):
            for b in range(a):
                l = rewrite(rewrite(x,a),b)
                r = rewrite(rewrite(x,b),a)
                if l != r:
                    key = 32*min(l,r)+max(l,r)
                    ways[key] = ways.get(key,0)+2*mult[a]*mult[b]
        swapped.append(ways)
    output = [[0,0] for _ in range(STEPS)]
    for tail in range(STEPS):
        marked = [20*sum(pay[x|(1<<i)]-pay[x&~(1<<i)] for i in range(5))
                  for x in range(32)]
        clock = [sum(mass*dist[i] for i,mass in row.items()) for row in swapped]
        for before in range(STEPS-tail):
            head = prefixes[before]
            output[before+tail][0] += sum(a*b for a,b in zip(head,marked))
            if before+tail+1<STEPS:
                output[before+tail+1][1] += sum(a*b for a,b in zip(head,clock))
        pay = [sum(mult[m]*pay[replacements[m][x]] for m in range(30))
               for x in range(32)]
        dist = [sum(mult[m]*dist[pulls[m][i]] for m in range(30))
                for i in range(1024)]
    return [tuple(x) for x in output]


def main():
    start = monotonic()
    digest = sha256()
    report = dict(complete=False, initial='iid Bernoulli 1/3', ages=STEPS,
                  bias_numerators=[], denominator=20, comparisons=0, agreement=True,
                  nonzero_order_sum=0)
    best = Fraction(-1)
    for j in range(-5,6):
        a,b = forward(j),backward(j)
        assert a==b
        for n,(der,transposed) in enumerate(a,1):
            assert der>0 and transposed>=0
            report['nonzero_order_sum'] += int(transposed>0)
            ratio = Fraction(transposed,der)
            if ratio>best:
                best = ratio
                den = 3**5*100**n
                report['largest_ratio'] = dict(j=j,n=n,ratio=str(best),
                                               derivative=str(Fraction(der,den)),
                                               transpositions=str(Fraction(transposed,den)))
            digest.update(repr((j,n,der,transposed)).encode('ascii'))
            report['comparisons'] += 1
        report['bias_numerators'].append(j)
        report['complete'] = j==5
        report['sha256'] = digest.hexdigest()
        report['wall_seconds'] = round(monotonic()-start,2)
        OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report['comparisons'],report['nonzero_order_sum'],report['wall_seconds'])


if __name__ == '__main__':
    main()
