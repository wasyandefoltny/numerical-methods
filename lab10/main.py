from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent
TOL = 1e-6

def f(x,y): return y+x

def exact(x): return 2*np.exp(x)-x-1

def rk(x,y,h):
    a=f(x,y); b=f(x+h/2,y+h*a/2)
    c=f(x+h/2,y+h*b/2); d=f(x+h,y+h*c)
    return y+h*(a+2*b+2*c+d)/6

def adams(x,y,xprev,yprev,h):
    g=f(x,y); gp=f(xprev,yprev); r=h/(x-xprev)
    pred=y+h*((1+r/2)*g-r*gp/2)
    z=pred
    for _ in range(2): z=y+h*(g+f(x+h,z))/2
    return z,pred

def fixed(method,h):
    n=round(2/h); x=np.linspace(0,2,n+1); y=np.ones(n+1); est=np.zeros(n+1)
    for i in range(n):
        if method=='RK4' or i==0: y[i+1]=rk(x[i],y[i],h)
        else:
            y[i+1],p=adams(x[i],y[i],x[i-1],y[i-1],h)
            est[i+1]=y[i+1]-p
    return x,y,est

def adaptive(method,tol=TOL):
    x=[0.]; y=[1.]; hs=[0.]; es=[0.]; h=.1; rejected=0
    while x[-1]<2-1e-14:
        t,v=x[-1],y[-1]; h=min(h,2-t)
        if method=='RK4' or len(x)==1:
            full=rk(t,v,h); half=rk(t+h/2,rk(t,v,h/2),h/2)
            z=half; err=abs(half-full)/15; order=5
        else:
            z,p=adams(t,v,x[-2],y[-2],h)
            # Difference of AB2 and trapezoid, scaled for variable step.
            r=h/(t-x[-2]); err=abs(z-p)*r/(3*(r+1)); order=3
        factor=min(2,max(.2,.85*(tol/max(err,1e-30))**(1/order)))
        if err<=tol:
            x.append(t+h); y.append(z); hs.append(h); es.append(err)
        else: rejected+=1
        h*=factor
    return np.array(x),np.array(y),np.array(hs),np.array(es),rejected

def main():
    rows=[]
    for method in ('Adams','RK4'):
        for h in (.08,.04,.02,.01,.005):
            x,y,e=fixed(method,h); rows.append((method,h,max(abs(y-exact(x))),abs(y[-1]-exact(2))))
        x,y,e=fixed(method,.01)
        if method=='RK4':
            _,fine,_=fixed(method,.005); e=16/15*(fine[::2]-y)
        np.savetxt(ROOT/(method+'_fixed.csv'),np.c_[x,y,exact(x),y-exact(x),e],delimiter=',',header='x,y,exact,signed_error,estimate',comments='')
        plt.figure(figsize=(7,3)); plt.plot(x,y-exact(x),label='Numerical minus exact'); plt.plot(x,e,label='Corrector minus predictor' if method=='Adams' else 'Runge estimate (exact minus numerical)'); plt.xlabel('x');plt.ylabel('Signed error');plt.legend();plt.grid();plt.tight_layout();plt.savefig(ROOT/(method+'_error.png'),dpi=150);plt.close()
        local_tol=TOL
        a,b,s,d,rejected=adaptive(method,local_tol)
        while max(abs(b-exact(a)))>TOL:
            local_tol/=10
            a,b,s,d,rejected=adaptive(method,local_tol)
        print(method,"final local tolerance:",local_tol)
        assert max(d)<=TOL and abs(a[-1]-2)<1e-12
        np.savetxt(ROOT/(method+'_adaptive.csv'),np.c_[a,b,s,d,b-exact(a)],delimiter=',',header='x,y,h,local_estimate,signed_error',comments='')
        plt.figure(figsize=(7,3));plt.step(a[1:],s[1:],where='pre');plt.xlabel('x');plt.ylabel('Accepted step h');plt.grid();plt.tight_layout();plt.savefig(ROOT/(method+'_step.png'),dpi=150);plt.close()
        print(method,'adaptive:',len(a)-1,'rejected:',rejected,'max estimate:',max(d),'max global error:',max(abs(b-exact(a))),'h range:',min(s[1:]),max(s))
    with open(ROOT/'convergence.csv','w') as out:
        print('method,h,max_error,end_error',file=out)
        for row in rows: print(*row,sep=',',file=out);print(*row)
    plt.figure(figsize=(7,3))
    for m in ('Adams','RK4'):
        data=[r for r in rows if r[0]==m];plt.loglog([r[1] for r in data],[r[2] for r in data],'o-',label=m)
    plt.xlabel('h');plt.ylabel('Maximum nodal error');plt.legend();plt.grid();plt.tight_layout();plt.savefig(ROOT/'convergence.png',dpi=150);plt.close()
    assert rows[4][2]<rows[0][2] and rows[-1][2]<rows[5][2]
if __name__=='__main__': main()
