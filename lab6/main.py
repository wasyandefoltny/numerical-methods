from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def matvec(A,x):
    return np.array([math.fsum(float(a)*float(b) for a,b in zip(row,x)) for row in A])

def norm(x):
    return float(np.max(np.abs(x)))

def lu(A):
    n=len(A); L=np.zeros_like(A); U=np.eye(n)
    for k in range(n):
        L[k:,k]=A[k:,k]-L[k:,:k]@U[:k,k]
        if abs(L[k,k])<1e-15: raise ValueError('Zero pivot')
        U[k,k+1:]=(A[k,k+1:]-L[k,:k]@U[:k,k+1:])/L[k,k]
    return L,U

def solve(L,U,b):
    n=len(b); y=np.zeros(n); x=np.zeros(n)
    for i in range(n): y[i]=(b[i]-L[i,:i]@y[:i])/L[i,i]
    for i in range(n-1,-1,-1): x[i]=y[i]-U[i,i+1:]@x[i+1:]
    return x

def main():
    n=100; rng=np.random.default_rng(42)
    A=rng.integers(-5,6,(n,n)).astype(float)/1024
    np.fill_diagonal(A,0)
    A+=np.diag(np.sum(abs(A),axis=1)+1)
    exact=np.full(n,2.5); b=matvec(A,exact)
    for name,v in [('A',A),('B',b)]: np.savetxt(ROOT/(name+'.txt'),v,fmt='%.17g')
    A=np.loadtxt(ROOT/'A.txt'); b=np.loadtxt(ROOT/'B.txt')
    L,U=lu(A)
    for name,v in [('L',L),('U',U)]: np.savetxt(ROOT/(name+'.txt'),v,fmt='%.17g')
    x=solve(L,U,b); history=[(0,norm(b-matvec(A,x)),norm(x-exact),0.)]
    for k in range(1,21):
        delta=solve(L,U,b-matvec(A,x)); x+=delta
        history.append((k,norm(b-matvec(A,x)),norm(x-exact),norm(delta)))
        if history[-1][1]<=1e-14 and norm(delta)<=1e-14: break
    assert norm(A-L@U)<1e-12 and history[-1][1]<=1e-14 and history[-1][3]<=1e-14
    np.savetxt(ROOT/'solution.txt',x,fmt='%.17g')
    np.savetxt(ROOT/'history.csv',history,delimiter=',',header='iteration,residual,solution_error,correction',comments='')
    print('LU max error:',np.max(abs(A-L@U)))
    print('Condition number:',np.linalg.cond(A))
    print('iteration, residual, solution error, correction')
    for row in history: print(*row)
    print('First five solution values:',x[:5])
    plt.plot([r[0] for r in history],[max(r[1],1e-18) for r in history],'o-',label='Residual'); plt.plot([r[0] for r in history],[max(r[2],1e-18) for r in history],'s-',label='Solution error'); plt.yscale('log'); plt.xticks(range(len(history))); plt.xlabel('Iteration'); plt.ylabel('Infinity norm (zero shown at 1e-18)'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/'refinement.png',dpi=160)
if __name__=='__main__': main()
