import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests

GPS = np.array([
 [48.164214,24.536044],[48.164983,24.534836],[48.165605,24.534068],
 [48.166228,24.532915],[48.166777,24.531927],[48.167326,24.530884],
 [48.167011,24.530061],[48.166053,24.528039],[48.166655,24.526064],
 [48.166497,24.523574],[48.166128,24.520214],[48.165416,24.517170],
 [48.164546,24.514640],[48.163412,24.512980],[48.162331,24.511715],
 [48.162015,24.509462],[48.162147,24.506932],[48.161751,24.504244],
 [48.161197,24.501793],[48.160580,24.500537],[48.160250,24.500106]
])

def distances(gps):
    p = np.radians(gps)
    d = np.diff(p, axis=0)
    a = np.sin(d[:,0]/2)**2 + np.cos(p[:-1,0])*np.cos(p[1:,0])*np.sin(d[:,1]/2)**2
    return np.r_[0, np.cumsum(2*6371000*np.arcsin(np.sqrt(np.clip(a,0,1))))]

def thomas(lower, diagonal, upper, rhs):
    b, r = diagonal.copy(), rhs.copy()
    for i in range(1,len(b)):
        w = lower[i-1]/b[i-1]
        b[i] -= w*upper[i-1]
        r[i] -= w*r[i-1]
    c = np.zeros_like(r)
    c[-1] = r[-1]/b[-1]
    for i in range(len(b)-2,-1,-1):
        c[i] = (r[i]-upper[i]*c[i+1])/b[i]
    return c

def spline(x,y):
    h = np.diff(x)
    slope = np.diff(y)/h
    n = len(x)
    lo, up = np.zeros(n-1), np.zeros(n-1)
    diag, rhs = np.ones(n), np.zeros(n)
    lo[:-1], up[1:] = h[:-1], h[1:]
    diag[1:-1] = 2*(h[:-1]+h[1:])
    rhs[1:-1] = 3*np.diff(slope)
    c = thomas(lo,diag,up,rhs)
    A = np.diag(diag)+np.diag(lo,-1)+np.diag(up,1)
    print("Tridiagonal system (lower, diagonal, upper, rhs):")
    print(np.c_[np.r_[0,lo],diag,np.r_[up,0],rhs])
    print("Residual:",np.max(np.abs(A@c-rhs)))
    b = slope-h*(2*c[:-1]+c[1:])/3
    d = np.diff(c)/(3*h)
    return np.c_[y[:-1],b,c[:-1],d]

def evaluate(x,coef,t,derivative=False):
    i = np.clip(np.searchsorted(x,t,side="right")-1,0,len(x)-2)
    z = t-x[i]
    a,b,c,d = coef[i].T
    return b+2*c*z+3*d*z*z if derivative else a+b*z+c*z*z+d*z*z*z

def fetch():
    locations = "|".join(f"{lat},{lon}" for lat,lon in GPS)
    response = requests.get("https://api.open-elevation.com/api/v1/lookup",params={"locations":locations},timeout=90)
    response.raise_for_status()
    rows = response.json()["results"]
    if len(rows)!=len(GPS):
        raise ValueError("Unexpected number of API results")
    if not np.allclose([[r["latitude"],r["longitude"]] for r in rows],GPS,atol=1e-6,rtol=0):
        raise ValueError("API coordinates do not match")
    y = np.array([r["elevation"] for r in rows],dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("Invalid elevation values")
    return y

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo",action="store_true",help="Synthetic data for testing only")
    args = p.parse_args()
    out = Path(__file__).parent / ("demo_results" if args.demo else "results")
    out.mkdir(exist_ok=True)
    x = distances(GPS)
    y = 1250+800*(x/x[-1])**1.4+15*np.sin(8*x/x[-1]) if args.demo else fetch()
    label = "SYNTHETIC DEMO" if args.demo else "Open-Elevation API"
    np.savetxt(out/"nodes.csv",np.c_[GPS,x,y],delimiter=",",header="latitude,longitude,distance_m,elevation_m",comments="")
    print(label)
    print(np.c_[GPS,x,y])
    t = np.linspace(0,x[-1],1000)
    full = spline(x,y)
    reference = evaluate(x,full,t)
    fig,ax = plt.subplots()
    ax.plot(x,y,"o-",label="Tabulated data")
    ax.set(xlabel="Distance (m)",ylabel="Elevation (m)",title=label+" — profile")
    ax.legend(); fig.savefig(out/"profile.png",dpi=150); plt.close(fig)
    fig,ax = plt.subplots()
    fig2,ax2 = plt.subplots()
    ax.plot(t,reference,"k--",label="21-node reference")
    for n in (10,15,20):
        idx = np.rint(np.linspace(0,len(x)-1,n)).astype(int)
        xx,yy = x[idx],y[idx]
        co = spline(xx,yy)
        print("Nodes:",n," coefficients a,b,c,d:")
        print(co)
        assert np.allclose(evaluate(xx,co,xx),yy)
        np.savetxt(out/f"coefficients_{n}.csv",co,delimiter=",",header="a,b,c,d",comments="")
        predicted = evaluate(xx,co,t)
        error = reference-predicted
        omitted = np.setdiff1d(np.arange(len(x)),idx)
        holdout = y[omitted]-evaluate(xx,co,x[omitted])
        print(f"n={n}: max reference deviation={np.max(np.abs(error)):.6f}; held-out RMSE={np.sqrt(np.mean(holdout**2)):.6f}")
        ax.plot(t,predicted,label=str(n))
        ax2.plot(t,error,label=str(n))
    ax.set(xlabel="Distance (m)",ylabel="Elevation (m)",title=label+" — splines")
    ax2.set(xlabel="Distance (m)",ylabel="Deviation (m)",title=label+" — error vs 21 nodes")
    ax.legend(); ax2.legend()
    fig.savefig(out/"splines.png",dpi=150); fig2.savefig(out/"errors.png",dpi=150)
    plt.close("all")
    rise = np.maximum(np.diff(y),0).sum()
    fall = np.maximum(-np.diff(y),0).sum()
    grade = evaluate(x,full,t,True)*100
    print("Distance:",x[-1],"Ascent:",rise,"Descent:",fall)
    print("Max/min gradient:",grade.max(),grade.min(),"Mean absolute gradient:",np.abs(grade).mean())
    print("Mechanical work (J):",80*9.81*rise)

if __name__ == "__main__":
    main()
