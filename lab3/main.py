from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).parent

def gauss(A, b):
    A, b = A.copy(), b.copy()
    n = len(b)
    for k in range(n):
        p = k + np.argmax(abs(A[k:, k]))
        A[[k,p]], b[[k,p]] = A[[p,k]], b[[p,k]]
        for i in range(k+1,n):
            q = A[i,k]/A[k,k]
            A[i,k:] -= q*A[k,k:]
            b[i] -= q*b[k]
    c = np.zeros(n)
    for i in range(n-1,-1,-1):
        c[i] = (b[i]-A[i,i+1:]@c[i+1:])/A[i,i]
    return c

def fit(x,y,m):
    V = np.vander(x,m+1,increasing=True)
    c = gauss(V.T@V,V.T@y)
    assert np.allclose(V@c,V@np.linalg.lstsq(V,y,rcond=None)[0],atol=1e-6)
    return c

def poly(x,c):
    return np.polynomial.polynomial.polyval(x,c)

def main():
    x,y = np.loadtxt(ROOT/'data.csv',delimiter=',',skiprows=1).T
    z = lambda t:(t-12.5)/11.5
    t = np.linspace(1,24,481)
    reference = np.interp(t,x,y)
    models, variance = [], []
    fig,ax=plt.subplots()
    for m in range(1,11):
        c=fit(z(x),y,m); models.append(c)
        variance.append(np.mean((y-poly(z(x),c))**2))
        ax.plot(t,reference-poly(z(t),c),label=str(m))
    ax.set(xlabel='Month',ylabel='Residual (°C)'); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(ROOT/'errors.png',dpi=150); plt.close(fig)
    best=int(np.argmin(variance)); c=models[best]
    future=np.arange(25,28); pred=poly(z(future),c)
    print('Variance:',variance); print('Best degree:',best+1); print('Forecast:',pred); print('Coefficients:',c)
    np.savetxt(ROOT/'variance.csv',np.c_[np.arange(1,11),variance],delimiter=',',header='degree,variance',comments='')
    np.savetxt(ROOT/'errors.csv',np.column_stack([t]+[reference-poly(z(t),c) for c in models]),delimiter=',',header='month,'+','.join('m'+str(i) for i in range(1,11)),comments='')
    plt.plot(range(1,11),variance,'o-'); plt.xlabel('Degree'); plt.ylabel('Mean squared error'); plt.tight_layout(); plt.savefig(ROOT/'variance.png',dpi=150); plt.close()
    plt.plot(t,poly(z(t),c),label='Fit'); plt.scatter(x,y,label='Input data'); plt.plot(np.r_[24,future],poly(z(np.r_[24,future]),c),'--o',label='Extrapolation'); plt.xlabel('Month'); plt.ylabel('Temperature (°C)'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/'fit.png',dpi=150); plt.close()
if __name__=='__main__': main()
