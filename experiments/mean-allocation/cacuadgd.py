"""CaCuAdGD: active step() supplied by the author, adapted to NumPy benchmarks.
Original H_hat=1e-8, cacu=16, alpha=3/(4*1.07). No change to acceptance
or regularization updates. Current objective cached across accepted steps.
GgHg uses analytic structured directional Hessian contraction once per outer
iteration, with no full Hessian or new derivative evaluations in the search.
The native initialization is independent of the benchmark step scale.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import itertools, math
from pathlib import Path
import numpy as np, pandas as pd
import check as base
P=Path(__file__).resolve().parent

def make_oracles(family,cond,n):
    w=np.geomspace(1/cond,1,n)
    if family.startswith('power'):
        p=int(family[5:])
        def value(x):
            q=float(np.dot(w*x,x))/2
            return q**p
        def GgHg(x):
            wx=w*x; q=float(np.dot(wx,x))/2
            g=p*q**(p-1)*wx
            # H = p q^(p-1) diag(w) + p(p-1)q^(p-2) wx wx^T.
            v=p*q**(p-1)*float(np.dot(w*g,g))
            if p>1: v+=p*(p-1)*q**(p-2)*float(wx@g)**2
            return g,v
    else:
        def value(x): return float(np.dot(w,2*np.sinh(x/2)**2))
        def GgHg(x):
            g=w*np.sinh(x)
            return g,float(np.dot(w*np.cosh(x)*g,g))
    return value,GgHg

def run(z,value,GgHg,N=5000):
    x=z.copy(); fx=value(x); f0=fx; H_hat=1e-8
    alpha=3/4/1.07; cacu=16
    es=[fx]; steps=[]; values=[1]; contractions=[0]; nval=1; nder=0; status='budget'
    for k in range(N):
        g,p=GgHg(x); nder+=1; gn=np.linalg.norm(g)
        if gn==0: status='stationary'; break
        if not np.isfinite(gn) or not np.isfinite(p): status='nonfinite'; break
        pe=p/gn/gn; M=pe**2/gn*1.07**2
        check=H_hat/cacu>M
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            if check:
                H_hat/=cacu
                den=np.sqrt(H_hat*gn); step=1/den; y=x-g/den; fy=value(y); nval+=1
                check=fy<=fx+.5*p/H_hat/gn-2/3*gn**1.5/np.sqrt(H_hat)
                if not check: H_hat*=cacu
            if not check:
                # Failure guard only; no fallback or alternative accepted step.
                for _ in range(2048):
                    H_used=max(M,H_hat); den=np.sqrt(H_used*gn); step=1/den
                    y=x-g/den; fy=value(y); nval+=1
                    check=fy<=fx-2/3*(1-alpha)*gn**1.5/np.sqrt(H_used)
                    if check: break
                    H_hat*=2
                    if not np.isfinite(H_hat): break
            if not check or not np.isfinite(fy) or not np.isfinite(step) or step<=0:
                status='search-failed';break
        x,fx=y,fy; steps.append(step); es.append(fx); values.append(nval); contractions.append(nder)
        if fx<=min(1e-12,1e-15*f0): status='precision';break
    a=np.asarray(es); hits=np.flatnonzero(np.maximum.accumulate(a[::-1])[::-1]<=1e-8); i=int(hits[0]) if len(hits) else N+1
    return dict(method='CaCuAdGD',stable=i,iterations=len(steps),status=status,final=a[-1],mean_step=np.mean(steps) if steps else np.nan,max_step=max(steps,default=np.nan),gradient_calls=nder,hessian_contractions=nder,value_calls=nval,stable_gradient_calls=contractions[i] if len(hits) else np.nan,stable_hessian_contractions=contractions[i] if len(hits) else np.nan,stable_value_calls=values[i] if len(hits) else np.nan),a,values,contractions

if __name__=='__main__':
    rows=[]; traces=[]
    for seed,cond,family in itertools.product([2,3],[10,1000],['power1','power3','power5','cosh3','cosh10','cosh25']):
        typ='power' if family.startswith('power') else 'cosh'; p=int(family[len(typ):]);z,o,beta=base.problem(50,cond,typ,p,seed)
        value,GgHg=make_oracles(family,cond,len(z))
        assert np.isclose(value(z),o(z)[0]); assert np.allclose(GgHg(z)[0],o(z)[1],rtol=1e-14,atol=0)
        out,e,vc,hc=run(z,value,GgHg);out.update(seed=seed,cond=cond,family=family);rows.append(out)
        traces.extend(dict(suite='smooth',seed=seed,cond=cond,family=family,method='CaCuAdGD',k=k,error=float(v),oracle_calls=hc[k],value_calls=vc[k],hessian_contractions=hc[k]) for k,v in enumerate(e))
    d=pd.DataFrame(rows);d.to_csv(P/'smooth_cacuadgd.csv',index=False);pd.DataFrame(traces).to_csv(P/'smooth_cacuadgd_traces.csv',index=False)
    print(d.groupby('family')[['stable','stable_gradient_calls','stable_value_calls']].median());print(d[['stable','stable_gradient_calls','stable_value_calls','iterations']].median());print(d.status.value_counts())
