from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

def M(t):
    return 50*math.exp(-0.1*t)+5*math.sin(t)

def D(h):
    return (M(1+h)-M(1-h))/(2*h)

def main():
    exact = -5*math.exp(-0.1)+5*math.cos(1)
    hs = sorted(a*10.0**k for k in range(-20,3) for a in range(1,10)) + [1000.0]
    errors = [abs(D(h)-exact) for h in hs]
    i = int(np.argmin(errors))
    h = 1e-3
    a,b,c = D(h),D(2*h),D(4*h)
    rr = a+(a-b)/3
    aitken = a-(b-a)**2/(c-2*b+a)
    p = math.log2(abs((c-b)/(b-a)))
    print(f'Exact: {exact:.15f}\nOptimal h: {hs[i]:.1e}; error: {errors[i]:.12e}')
    for name,value in [('D(h)',a),('D(2h)',b),('D(4h)',c),('Runge-Romberg',rr),('Aitken',aitken)]:
        print(f'{name}: {value:.15f}; error: {abs(value-exact):.12e}')
    print(f'Order: {p:.9f}')
    assert abs(rr-exact)<abs(a-exact)
    assert abs(aitken-exact)<abs(a-exact)
    assert abs(p-2)<0.001
    np.savetxt(ROOT/'errors.csv',np.c_[hs,errors],delimiter=',',header='h,absolute_error',comments='')
    plt.loglog(hs,errors); plt.scatter(hs[i],errors[i],label='Minimum')
    plt.xlabel('h'); plt.ylabel('Absolute error'); plt.legend(); plt.grid(True,which='both',alpha=.2); plt.tight_layout()
    plt.savefig(ROOT/'errors.png',dpi=150); plt.close()

if __name__ == '__main__':
    main()
