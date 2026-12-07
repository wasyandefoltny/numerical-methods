from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
EPS=1e-10

def f(x): return math.sin(x)-0.5
def df(x): return math.cos(x)
def ddf(x): return -math.sin(x)

def root(method, a, b):
    x=(a+b)/2
    history=[(0,x,abs(f(x)),0.)]
    sign=1 if df(x)>0 else -1
    points=[a,x,b]
    for k in range(1,201):
        if method=='Simple iteration': z=x-sign*f(x)
        elif method=='Newton': z=x-f(x)/df(x)
        elif method=='Chebyshev': z=x-f(x)/df(x)-ddf(x)*f(x)**2/(2*df(x)**3)
        elif method=='Chord':
            u,v=points[-2:]; z=v-f(v)*(v-u)/(f(v)-f(u))
        elif method=='Parabola':
            u,v,w=points; h1=v-u; h2=w-v
            d1=(f(v)-f(u))/h1; d2=(f(w)-f(v))/h2
            A=(d2-d1)/(h1+h2); B=d2+h2*A; C=f(w)
            z=w-2*C/(B+math.copysign(math.sqrt(B*B-4*A*C),B))
        else:
            z=0.
            for i,u in enumerate(points):
                term=u
                for j,v in enumerate(points):
                    if i!=j: term*= -f(v)/(f(u)-f(v))
                z+=term
        history.append((k,z,abs(f(z)),abs(z-x)))
        if abs(f(z))<EPS and abs(z-x)<EPS: return z,history
        if abs(f(z))<1e-15:
            history.append((k+1,z,abs(f(z)),0.)); return z,history
        points=points[1:]+[z]; x=z
    raise RuntimeError('No convergence')

def horner(c,x):
    p=c[0]; d=0
    for a in c[1:]: d=d*x+p; p=p*x+a
    return p,d

def polynomial_newton(c,x):
    for k in range(1,201):
        p,d=horner(c,x); z=x-p/d
        if abs(z-x)<EPS and abs(horner(c,z)[0])<EPS: return z,k
        x=z
    raise RuntimeError('Newton failed')

def lin(c,alpha,beta):
    for k in range(1,201):
        p=-2*alpha; q=alpha*alpha+beta*beta
        quotient,_=np.polydiv(c,[1,p,q]); b2,b3=quotient[-1],quotient[-2]
        q1=c[-1]/b2; p1=(c[-2]*b2-c[-1]*b3)/(b2*b2)
        a1=-p1/2; b1=math.sqrt(q1-a1*a1)
        if max(abs(a1-alpha),abs(b1-beta))<EPS and abs(horner(c,complex(a1,b1))[0])<EPS: return complex(a1,b1),k
        alpha,beta=a1,b1
    raise RuntimeError('Lin failed')

def main():
    x=np.linspace(0,4,41); y=np.array([f(t) for t in x]); np.savetxt(ROOT/'tabulation.txt',np.c_[x,y],fmt='%.12g')
    brackets=[(a,b) for a,b in zip(x[:-1],x[1:]) if f(a)*f(b)<0]
    methods=['Simple iteration','Newton','Chebyshev','Chord','Parabola','Inverse interpolation']
    results=[]
    for i,(a,b) in enumerate(brackets):
        for method in methods:
            z,h=root(method,a,b); assert abs(f(z))<EPS and h[-1][3]<EPS
            results.append((i+1,method,z,len(h)-1,abs(f(z))))
    c=np.loadtxt(ROOT/'coefficients.txt'); real,k=polynomial_newton(c,3.2); complex_root,l=lin(c,0.1,1.05)
    assert abs(real-3)<EPS and abs(complex_root-1j)<EPS
    with open(ROOT/'results.txt','w') as out:
        for row in results: print(*row,file=out)
        print('Polynomial Newton:',real,k,abs(horner(c,real)[0]),file=out)
        print('Lin:',complex_root,l,abs(horner(c,complex_root)[0]),file=out)
    print((ROOT/'results.txt').read_text())
    t=np.linspace(0,4,500); plt.plot(t,np.sin(t)-.5); plt.scatter([math.pi/6,5*math.pi/6],[0,0]); plt.axhline(0,color='gray'); plt.xlabel('x'); plt.ylabel('F(x)'); plt.grid(); plt.tight_layout(); plt.savefig(ROOT/'function.png'); plt.close()
    t=np.linspace(-2,4,500); plt.plot(t,np.polyval(c,t)); plt.axhline(0,color='gray'); plt.scatter([real],[0]); plt.xlabel('x'); plt.ylabel('P(x)'); plt.grid(); plt.tight_layout(); plt.savefig(ROOT/'polynomial.png'); plt.close()
if __name__=='__main__': main()
