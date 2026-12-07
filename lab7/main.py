from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
EPS = 1e-14

def matvec(A, x):
    return A @ x

def norm(x):
    return np.max(np.abs(x))

def matrix_norm(A):
    return np.max(np.sum(np.abs(A), axis=1))

def generate():
    rng = np.random.default_rng(42)
    A = rng.integers(-5, 6, (100, 100)).astype(float)/1024
    np.fill_diagonal(A, 0)
    A += np.diag(1 + np.sum(abs(A), axis=1))
    b = matvec(A, np.full(100, 2.5))
    np.savetxt(ROOT/'A.txt', A, fmt='%.17g')
    np.savetxt(ROOT/'B.txt', b, fmt='%.17g')
    return np.loadtxt(ROOT/'A.txt'), np.loadtxt(ROOT/'B.txt')

def iterate(A, b, method):
    x = np.ones(len(b))
    d = np.diag(A)
    tau = 1/matrix_norm(A)
    history = [(0, norm(matvec(A,x)-b), norm(x-2.5), 0.)]
    for k in range(1, 10001):
        old = x.copy()
        if method == 'Simple iteration':
            x = old + tau*(b-matvec(A,old))
        elif method == 'Jacobi':
            x = old + (b-matvec(A,old))/d
        else:
            for i in range(len(b)):
                x[i] = (b[i]-A[i,:i]@x[:i]-A[i,i+1:]@old[i+1:])/d[i]
        r, e, delta = norm(matvec(A,x)-b), norm(x-2.5), norm(x-old)
        history.append((k,r,e,delta))
        if delta < EPS and r <= EPS:
            return x, np.array(history)
    raise RuntimeError('No convergence')

def main():
    A,b = generate()
    print('Diagonal margin:',min(np.diag(A)-(np.sum(abs(A),axis=1)-np.diag(A))))
    print('Simple iteration contraction:',matrix_norm(np.eye(len(b))-A/matrix_norm(A)))
    print('Jacobi contraction:',matrix_norm(np.eye(len(b))-A/np.diag(A)[:,None]))
    for name in ('Simple iteration','Jacobi','Gauss-Seidel'):
        x,h = iterate(A,b,name)
        assert norm(x-2.5)<EPS
        print(name, 'iterations/residual/error/change:', *h[-1])
        print('First five:',x[:5])
        stem=name.lower().replace(' ','_')
        np.savetxt(ROOT/(stem+'.csv'),h,delimiter=',',header='iteration,residual,error,change',comments='')
        np.savetxt(ROOT/(stem+'_solution.txt'),x,fmt='%.17g')
        plt.semilogy(h[:,0],np.maximum(h[:,1],1e-18),'o-',label=name)
    plt.xlabel('Iteration'); plt.ylabel('Residual infinity norm'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(ROOT/'convergence.png',dpi=160)
if __name__=='__main__': main()