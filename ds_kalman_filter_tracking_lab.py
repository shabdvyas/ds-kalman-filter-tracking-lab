#!/usr/bin/env python3
"""Kalman filter tracking lab: estimate position and velocity of a moving object from noisy measurements."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def mat_mul(A,B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def mat_add(A,B): return [[a+b for a,b in zip(ra,rb)] for ra,rb in zip(A,B)]
def transpose(A): return [list(c) for c in zip(*A)]

class Kalman1D:
    def __init__(self,dt=1.0,process_noise=0.05,meas_noise=2.0):
        self.dt=dt; self.x=[0.0,0.0]; self.P=[[10,0],[0,10]]
        self.F=[[1,dt],[0,1]]; self.Q=[[process_noise,0],[0,process_noise]]
        self.R=meas_noise
    def predict(self):
        self.x=[self.x[0]+self.dt*self.x[1],self.x[1]]
        self.P=mat_add(mat_mul(mat_mul(self.F,self.P),transpose(self.F)),self.Q)
    def update(self,z):
        y=z-self.x[0]; S=self.P[0][0]+self.R
        K=[self.P[0][0]/S,self.P[1][0]/S]
        self.x=[self.x[i]+K[i]*y for i in range(2)]
        self.P=[[self.P[i][j]-K[i]*self.P[0][j] for j in range(2)] for i in range(2)]
        return K
    def step(self,z):
        self.predict(); return self.update(z)

def simulate(meas_noise=2.0,process_noise=0.05,steps=60):
    true_pos,true_vel=0.0,1.4; kf=Kalman1D(1.0,process_noise,meas_noise)
    raw_err,filt_err,vel_err=[],[],[]
    for t in range(steps):
        if t==30: true_vel=0.4
        true_pos+=true_vel
        z=true_pos+random.gauss(0,math.sqrt(meas_noise))
        kf.step(z)
        raw_err.append(z-true_pos); filt_err.append(kf.x[0]-true_pos); vel_err.append(kf.x[1]-true_vel)
    return kf,raw_err,filt_err,vel_err

def main():
    print("=== Kalman Filter Tracking Lab ===")
    for mn in (0.5,2.0,8.0):
        random.seed(7)
        kf,raw,filt,vel=simulate(meas_noise=mn)
        print(f"meas noise var={mn}: raw RMSE={math.sqrt(mean([e*e for e in raw])):.3f} "
              f"filtered RMSE={math.sqrt(mean([e*e for e in filt])):.3f} velocity RMSE={math.sqrt(mean([e*e for e in vel])):.3f}")
    random.seed(7); kf,raw,filt,vel=simulate()
    print(f"Final estimate pos={kf.x[0]:.2f} vel={kf.x[1]:.2f} (true vel after slowdown=0.40)")
    print("Covariance P:",[[round(v,3) for v in row] for row in kf.P])
    print("The filter trusts the model more when the sensor is noisy.")

if __name__=="__main__":
    main()
