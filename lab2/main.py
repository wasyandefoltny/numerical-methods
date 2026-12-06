from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
def differences(x,y):
    n=len(x); d=np.full((n,n),np.nan); d[:,0]=y
    for k in range(1,n):
        for i in range(n-k):
            d[i,k]=(d[i+1,k-1]-d[i,k-1])/(x[i+k]-x[i])
    return d
def newton(x,y,t):
    c=differences(x,y)[0]; p=np.zeros_like(np.asarray(t,dtype=float))+c[-1]
    for k in range(len(x)-2,-1,-1):
        p=c[k]+(t-x[k])*p
    return p
def factorial(x,y,t):
    h=x[1]-x[0]
    if not np.allclose(np.diff(x),h): raise ValueError('Uniform nodes required')
    q=(t-x[0])/h; delta=np.array(y,dtype=float)
    p=np.zeros_like(np.asarray(t,dtype=float))+delta[0]; term=1.0
    for k in range(1,len(x)):
        delta=np.diff(delta); term=term*(q-k+1)/k; p=p+delta[0]*term
    return p
def main():
    raw=np.loadtxt(ROOT/'data.csv',delimiter=',',skiprows=1)
    x,y=raw[:,0]/10000,raw[:,1]
    t=np.linspace(1,16,1001)
    ref=lambda z:newton(x,y,z)
    u=np.linspace(1,16,5)
    prediction=float(ref(12.0)); other=float(factorial(u,ref(u),12.0))
    assert abs(prediction-other)<1e-8
    assert np.allclose(ref(x),y)
    print('Divided differences (x = dataset size / 10000):')
    print(differences(x,y))
    print(f'Newton={prediction:.9f}; factorial={other:.9f}')
    np.savetxt(ROOT/'differences.csv',differences(x,y),delimiter=',')
    plt.figure(); plt.plot(t*10000,ref(t),label='Newton'); plt.scatter(raw[:,0],y,label='Measured'); plt.scatter([120000],[prediction],label='Prediction'); plt.xlabel('Dataset size'); plt.ylabel('Training time (s)'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/'prediction.png',dpi=150); plt.close()
    f=lambda z:1/(1+25*z*z)
    rows=[]
    for mode in ('fixed_interval','fixed_step'):
        plt.figure()
        for n in (5,10,20):
            a,b=(-1,1) if mode=='fixed_interval' else (-0.1*(n-1)/2,0.1*(n-1)/2)
            nodes=np.linspace(a,b,n); grid=np.linspace(a,b,1001)
            yn=f(nodes); exact=f(grid)
            p=newton(nodes,yn,grid); pf=factorial(nodes,yn,grid)
            err=np.abs(exact-p)
            rows.append((mode,n,(b-a)/(n-1),float(err.max()),float(np.sqrt(np.mean(err**2))),float(np.max(np.abs(p-pf)))))
            plt.plot(grid,err,label=f'n={n}')
        plt.xlabel('Scaled argument'); plt.ylabel('Absolute error'); plt.legend(); plt.tight_layout(); plt.savefig(ROOT/(mode+'.png'),dpi=150); plt.close()
    with open(ROOT/'errors.csv','w') as f_out:
        f_out.write('mode,n,h,max_error,rmse,method_difference\n')
        for row in rows:
            f_out.write(','.join(map(str,row))+'\n'); print(*row)
    for n in (5,10,20):
        u=np.linspace(1,16,n); v=ref(u)
        print('Resampled',n,float(newton(u,v,12.0)),float(factorial(u,v,12.0)))
if __name__=='__main__':
    main()
