"""Suh--Ma (arXiv:2505.11670v1), Algorithm 2, Sec. 5.3.
Common initialization from the existing smooth benchmark (not the authors' pilot).
Reverse Bregman remainder evaluated by the same algebraically stable family
oracle as the original benchmark, with endpoints interchanged.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import itertools, math
from pathlib import Path
import numpy as np, pandas as pd
import check as base
P=Path(__file__).resolve().parent
METHODS=['AdaGD1','AdaGDhalf','AdaGD0']
def AB(m,k):
    if m=='AdaGD1': return (k+5)/2,(k+1)/2
    if m=='AdaGDhalf': return 2*math.sqrt(k+4),2*math.sqrt(k+2)-2
    if m=='AdaGD0': return 3.,1.25
    raise ValueError(m)
def run(x,oracle,beta,l,m,N=5000):
    x=x.copy(); f,g,q=oracle(x); f0=f; errors=[f]; steps=[]; status='budget'
    for k in range(N):
        s=-l*g; y=x+s; fy,gy,qy=oracle(y); steps.append(l);errors.append(fy)
        if not np.isfinite(fy) or not np.all(np.isfinite(gy)): status='nonfinite';break
        if fy<=min(1e-12,1e-15*f0): status='precision';break
        if not np.any(y-x) or not np.any(gy): status='stationary';break
        # Algorithm 2 uses D_f(x^k,x^{k+1}) in the denominator.
        # Use the actual represented displacement for the stable reverse remainder.
        rev=beta(y,x-y,gy,qy,q); dg=gy-g; yy=float(dg@dg)
        if not np.isfinite(rev) or rev<0: status='invalid-remainder';break
        a,b=AB(m,k); ap=0. if k==0 else AB(m,k-1)[0]; bn=AB(m,k+1)[1]
        invL=2*rev/yy if yy>0 else math.inf
        nxt=min((ap+1)/a*l,invL/(a/b+(bn+1)/a))
        if not np.isfinite(nxt) or nxt<=0: status='bad-step';break
        x,f,g,q,l=y,fy,gy,qy,nxt
    e=np.array(errors); hit=np.flatnonzero(np.maximum.accumulate(e[::-1])[::-1]<=1e-8)
    return dict(method=m,stable=int(hit[0]) if len(hit) else N+1,iterations=len(steps),status=status,final=e[-1],mean_step=np.mean(steps),max_step=max(steps)),e,steps
if __name__=='__main__':
    rows=[]; traces=[]
    for seed,cond,family,scale in itertools.product([2,3],[10,1000],['power1','power3','power5','cosh3','cosh10','cosh25'],[1,1e-4]):
        typ='power' if family.startswith('power') else 'cosh'; p=int(family[len(typ):]);z,o,beta=base.problem(50,cond,typ,p,seed);l=base.init(z,o,beta,1,scale)[3]
        for m in METHODS:
            out,e,steps=run(z,o,beta,l,m);out.update(seed=seed,cond=cond,family=family,scale=scale,init=l);rows.append(out)
            if seed==2 and cond==1000 and scale==1:
                traces.extend(dict(suite='smooth',family=family,method=m,k=k,error=float(v)) for k,v in enumerate(e))
    pd.DataFrame(rows).to_csv(P/'smooth_adagd.csv',index=False)
    pd.DataFrame(traces).to_csv(P/'smooth_adagd_traces.csv',index=False)
    print(pd.DataFrame(rows).groupby('method').agg({'stable':'median','iterations':'median'})); print(pd.DataFrame(rows).groupby(['method','status']).size())
