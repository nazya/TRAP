"""Iannelli (2025), arXiv:2508.19100v1, (9), (14), Sec. IV, fixed gamma=.7.
Independent implementation: search for a feasible step up to the growth cap,
using halving followed by bracket refinement to 1% relative width. Not the
original MATLAB protocol. The matched initial step is the first trial cap.
Each trial calls the combined objective/gradient oracle; cache accepted data.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import itertools, math
from pathlib import Path
import numpy as np, pandas as pd
import check as base
P=Path(__file__).resolve().parent

def run(z,o,l,N=5000,gamma=.7):
    x=z.copy(); f,g,_=o(x); f0=f; es=[f]; steps=[]; calls=[0]; ncall=0; status='budget'
    for k in range(N):
        cap=l if k==0 else l/gamma**2
        def trial(a):
            nonlocal ncall
            y=x-a*g
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                fy,gy,_=o(y); ncall+=1
                r=np.linalg.norm(y-x); d=np.linalg.norm(gy-g)
            ok=np.isfinite(fy) and np.all(np.isfinite(gy)) and r>0 and a*d<=gamma*r
            return ok,y,fy,gy
        a=cap; ok,y,fy,gy=trial(a)
        if not ok:
            hi=a
            for _ in range(100):
                a*=.5; ok,y,fy,gy=trial(a)
                if ok:break
                hi=a
            if not ok:status='search-failed';break
            # Retain feasible endpoint; no monotonicity assumption needed for feasibility.
            lo=a
            for _ in range(20):
                if hi-lo<=.01*lo:break
                mid=(hi+lo)/2; valid,ym,fm,gm=trial(mid)
                if valid:lo=mid;y,fy,gy=ym,fm,gm
                else:hi=mid
            a=lo
        steps.append(a); es.append(fy); calls.append(ncall)
        if fy<=min(1e-12,1e-15*f0):status='precision';break
        if not np.any(gy):status='stationary';break
        x,f,g,l=y,fy,gy,a
    e=np.asarray(es); hit=np.flatnonzero(np.maximum.accumulate(e[::-1])[::-1]<=1e-8)
    i=int(hit[0]) if len(hit) else N+1
    return dict(method='AFFGD',stable=i,iterations=len(steps),status=status,final=e[-1],mean_step=np.mean(steps) if steps else np.nan,max_step=max(steps,default=np.nan),oracle_calls=ncall,extra_trials=ncall-len(steps),stable_calls=calls[i] if len(hit) else np.nan),e,calls
if __name__=='__main__':
    rows=[];traces=[]
    for seed,cond,family,scale in itertools.product([2,3],[10,1000],['power1','power3','power5','cosh3','cosh10','cosh25'],[1,1e-4]):
        typ='power' if family.startswith('power') else 'cosh';p=int(family[len(typ):]);z,o,beta=base.problem(50,cond,typ,p,seed);l=base.init(z,o,beta,1,scale)[3]
        out,e,calls=run(z,o,l);out.update(seed=seed,cond=cond,family=family,scale=scale,init=l);rows.append(out)
        if seed==2 and cond==1000 and scale==1:
            traces.extend(dict(suite='smooth',family=family,method='AFFGD',k=k,error=float(v),oracle_calls=calls[k]) for k,v in enumerate(e))
    d=pd.DataFrame(rows);d.to_csv(P/'smooth_affgd.csv',index=False);pd.DataFrame(traces).to_csv(P/'smooth_affgd_traces.csv',index=False)
    print(d.groupby('family')[['stable','stable_calls','iterations','oracle_calls','extra_trials']].median()); print(d[['stable','stable_calls','iterations','oracle_calls','extra_trials']].median());print(d.status.value_counts())
