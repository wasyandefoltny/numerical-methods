from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent

def hooke_jeeves(f, start, step=0.5, q=2, p=1, eps1=1e-8, eps2=1e-12):
    x = np.array(start, dtype=float)
    h = np.full(len(x), step)
    history = [(*x, f(x))]
    def explore(base):
        z = base.copy()
        for i in range(len(z)):
            for sign in (1, -1):
                trial = z.copy(); trial[i] += sign*h[i]
                if f(trial) < f(z):
                    z = trial; break
        return z
    for iteration in range(1, 100000):
        previous = f(x)
        y = explore(x)
        if f(y) < f(x):
            history.append((*y, f(y)))
            while True:
                z = explore(y+p*(y-x))
                if f(z) >= f(y): break
                x,y = y,z
                history.append((*y, f(y)))
            x=y
        else:
            h /= q
        if max(h) < eps1 and abs(previous-f(x)) < eps2:
            return x, np.array(history), iteration
    raise RuntimeError('Iteration limit')

def rosenbrock(z):
    x,y=z; return 100*(x*x-y)**2+(x-1)**2

def residual(z):
    x,y=z; return np.array([x*x+y*y-5, y-x*x+2])

def objective(z):
    r=residual(z); return r@r

def main():
    for name,f,start in [('rosenbrock',rosenbrock,(-1.2,0)),('system',objective,(1.5,0.5))]:
        x,h,k=hooke_jeeves(f,start)
        np.savetxt(ROOT/(name+'_trajectory.csv'),h,delimiter=',',header='x,y,objective',comments='')
        print(name, 'point:',x,'objective:',f(x),'steps:',len(h)-1,'outer iterations:',k)
        assert f(x)<1e-10
        if name=='system':
            print('Residual:',residual(x)); assert np.max(np.abs(residual(x)))<1e-5
        else: assert np.max(np.abs(x-1))<1e-5
        u=np.linspace(min(h[:,0])-.25,max(h[:,0])+.25,220)
        v=np.linspace(min(h[:,1])-.25,max(h[:,1])+.25,220)
        X,Y=np.meshgrid(u,v); Z=np.array([f(z) for z in zip(X.ravel(),Y.ravel())]).reshape(X.shape)
        plt.figure(figsize=(6,4)); plt.contour(X,Y,Z,levels=np.geomspace(1e-5,max(Z.max(),1),20)); plt.plot(h[:,0],h[:,1],'o-',ms=2,lw=1); plt.xlabel('x');plt.ylabel('y');plt.tight_layout();plt.savefig(ROOT/(name+'.png'),dpi=150);plt.close()
    t=np.linspace(-2.3,2.3,500);plt.figure(figsize=(6,4));plt.plot(t,t*t-2,label='y=x²−2');u=np.linspace(-np.sqrt(5),np.sqrt(5),500);v=np.sqrt(np.maximum(5-u*u,0));plt.plot(u,v,label='x²+y²=5');plt.plot(u,-v,color=plt.gca().lines[-1].get_color());plt.scatter([np.sqrt((3+np.sqrt(13))/2),-np.sqrt((3+np.sqrt(13))/2)],[(-1+np.sqrt(13))/2]*2);plt.legend();plt.xlabel('x');plt.ylabel('y');plt.grid();plt.tight_layout();plt.savefig(ROOT/'equations.png',dpi=150);plt.close()
if __name__=='__main__': main()
