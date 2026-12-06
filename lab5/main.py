from pathlib import Path
from math import sin, exp, pi, sqrt, erf, log2, fsum
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).parent

def f(x):
    return 50+20*sin(pi*x/12)+5*exp(-0.2*(x-12)**2)

EXACT = 1200+5*sqrt(pi/0.2)*erf(12*sqrt(0.2))

def simpson(n):
    if n < 2 or n % 2:
        raise ValueError('n must be positive and even')
    h=24/n
    return h/3*fsum((1 if i in (0,n) else 4 if i%2 else 2)*f(i*h) for i in range(n+1))

def adaptive(tol):
    count=0
    def value(x):
        nonlocal count
        count+=1
        return f(x)
    def panel(a,b,fa,fm,fb):
        return (b-a)*(fa+4*fm+fb)/6
    def rec(a,b,fa,fm,fb,s,eps,depth):
        m=(a+b)/2
        fl,fr=value((a+m)/2),value((m+b)/2)
        l,r=panel(a,m,fa,fl,fm),panel(m,b,fm,fr,fb)
        d=l+r-s
        if abs(d)<=15*eps:
            return l+r+d/15
        if depth==0: raise RuntimeError('Depth limit')
        return rec(a,m,fa,fl,fm,l,eps/2,depth-1)+rec(m,b,fm,fr,fb,r,eps/2,depth-1)
    fa,fm,fb=value(0),value(12),value(24)
    return rec(0,24,fa,fm,fb,panel(0,24,fa,fm,fb),tol,40),count

def main():
    ns=np.arange(10,1001,2); vals=np.array([simpson(int(n)) for n in ns]); errors=abs(vals-EXACT)
    nopt=int(ns[np.flatnonzero(errors<=1e-12)[0]])
    n0=max(8,8*round(nopt/80))
    a,b,c=[simpson(n) for n in (n0//4,n0//2,n0)]
    rr=c+(c-b)/15
    ait=a-(b-a)**2/(c-2*b+a)
    p=log2(abs((a-b)/(b-c)))
    print(f'Exact: {EXACT:.15f}\nNopt: {nopt}, error: {abs(simpson(nopt)-EXACT):.15g}\nN0: {n0}')
    for name,v in [('Simpson N0/4',a),('Simpson N0/2',b),('Simpson N0',c),('Runge-Romberg',rr),('Aitken',ait)]: print(f'{name}: {v:.15f}, error {abs(v-EXACT):.15g}')
    print('Observed order:',p)
    np.savetxt(ROOT/'errors.csv',np.c_[ns,vals,errors],delimiter=',',header='N,integral,error',comments='')
    rows=[]
    for tol in (1e-2,1e-4,1e-6,1e-8,1e-10,1e-12):
        v,k=adaptive(tol); rows.append((tol,v,abs(v-EXACT),k)); print('Adaptive:',*rows[-1])
    np.savetxt(ROOT/'adaptive.csv',rows,delimiter=',',header='tolerance,integral,error,evaluations',comments='')
    t=np.linspace(0,24,500); plt.plot(t,[f(x) for x in t]); plt.xlabel('Time (h)'); plt.ylabel('Server load'); plt.grid(); plt.tight_layout(); plt.savefig(ROOT/'load.png',dpi=150); plt.close()
    plt.semilogy(ns,np.maximum(errors,1e-16)); plt.axhline(1e-12,ls='--',label='Target'); plt.xlabel('Subintervals N'); plt.ylabel('Absolute error (zero shown at 1e-16)'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/'errors.png',dpi=150); plt.close()
    plt.loglog([r[0] for r in rows],[max(r[2],1e-16) for r in rows],'o-',label='Actual error'); plt.loglog([r[0] for r in rows],[r[0] for r in rows],'--',label='Tolerance'); plt.xlabel('Tolerance'); plt.ylabel('Absolute error'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/'adaptive.png',dpi=150); plt.close()
    assert abs(adaptive(1e-8)[0]-EXACT)<1e-8
    assert abs(simpson(nopt)-EXACT)<=1e-12
if __name__=='__main__': main()
