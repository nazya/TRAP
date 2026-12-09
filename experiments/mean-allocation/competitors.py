"""Matched competitors: AdaBB/AdaPBB (arXiv:2401.08024v1, Algs. 1/3) and adaPGM (arXiv:2301.04431v4, Alg. 2.1). Same initial points, steps, budgets and diagnostic targets as check.py. No per-instance tuning."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys, math,itertools
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'joint'))
from smoothbase import problem,init
from joint import spend
from proxbase import instances,norm,dot
A=math.sqrt(6)-1;nu=(math.sqrt(6)-2)/2;tau=nu/2;B=1+A
METHODS=[('AdaBB','bb',1,'geo',False),('adaPGM','pgm',1,'geo',False)]
def competitor(kind,l,theta,s,dg,composite=False):
 ss=dot(s,s); yy=dot(dg,dg); sy=dot(s,dg)
 if kind=='pgm':
  delta=l*l*yy/ss-l*sy/ss
  nxt=l*min(math.sqrt(1+theta),.5/math.sqrt(delta) if delta>0 else math.inf)
  return nxt,nxt/l
 bb=sy/yy if yy>0 else math.inf
 if bb>=l:
  nxt=l*math.sqrt(1+theta);return nxt,nxt/l
 if bb>l/2:
  return (l/math.sqrt(2),0.) if composite else (bb,2*bb/l-1)
 nxt=bb/math.sqrt(2);return nxt,0. if composite else nxt/l

def update(l,r,ng,sec,d,W,C,kind,sigma,policy,R,k):
 U=(A-nu)*r+R; Wmax=W+(1-tau)*l; H=B*ng*(sigma/sec)**2 if sec>0 else math.inf
 if d>=0:U+=2*(Wmax if kind=='s' else W+l)*d;W=Wmax
 elif kind=='j':
  J=min(C,2*(-d)*Wmax)
  p=min(J,max(0.,U+C-H)) if policy=='full' else spend(C,U,H,J)
  W=p/(2*(-d));C=max(0.,C-p)
 else:W=0.
 cost={'geo':lambda:math.sqrt(U)*math.sqrt(U+C),'fresh':lambda:U,'half':lambda:U+.5*C,'full':lambda:U+C}[policy]()
 nxt=math.sqrt(min(H,cost)/(B*ng))
 if k==0:nxt=min(nxt,l)
 raw=C+U-B*nxt*nxt*ng
 return nxt,W,max(0.,raw),max(0.,-raw)/max(U+C,1e-300)
def smooth(z,o,beta,l,m,N=5000,trace=None):
 name,kind,sigma,policy,recycle=m;x=z.copy();f,g,q=o(x);f0=f;W=C=0.;theta=1.;es=[f];ls=[];err=0.;status='budget'
 for k in range(N):
  s=-l*g;y=x+s;r=float(s@s)
  with np.errstate(over='ignore',invalid='ignore',divide='ignore'):fy,gy,qy=o(y);b=beta(x,s,g,q,qy)
  ls.append(l);es.append(fy)
  if not np.isfinite(fy) or not np.all(np.isfinite(gy)) or not np.isfinite(b):status='nonfinite';break
  ng=float(gy@gy)
  if fy<=min(1e-12,1e-15*f0) or r==0 or ng==0:status='precision';break
  sec=max(0.,float((gy-g)@s)/r);d=r/l-b
  if kind in ('bb','pgm'):
   nxt,theta=competitor(kind,l,theta,s,gy-g)
  elif kind=='ad':
   den=2*l*l*float((gy-g)@(gy-g))/r-1;nxt=min(l*math.sqrt(2/3+theta),l/math.sqrt(den) if den>0 else math.inf);theta=nxt/l
  else:nxt,W,C,e=update(l,r,ng,sec,d,W,C,kind,sigma,policy,0.,k);err=max(err,e)
  if not math.isfinite(nxt) or nxt<=0:status='bad-step';break
  x,f,g,q,l=y,fy,gy,qy,nxt
 a=np.asarray(es);
 if trace is not None: trace.update(error=a.copy(),step=np.asarray(ls))
 hit=np.flatnonzero(np.maximum.accumulate(a[::-1])[::-1]<=1e-8)
 return dict(method=name,stable=int(hit[0]) if len(hit) else N+1,iterations=len(ls),status=status,final=a[-1],mean_step=np.mean(ls),max_step=max(ls),overdraft=err)
def proxsolve(o,prox,pen,x0,l,m,N,tol,trace=None):
 name,kind,sigma,policy,recycle=m;x=x0.copy();f,g=o(x);psi=pen(x);F=f+psi;W=C=0.;vp=None;theta=1.;rs=[];ls=[];good=0;err=0.;status='budget'
 for k in range(N):
  y=prox(x-l*g,l);s=y-x;r=norm(s);fy,gy=o(y);psiy=pen(y);Fy=fy+psiy;res=r/l;v=gy-g-s/l;vn=norm(v)
  rs.append(res);ls.append(l)
  if not np.isfinite(Fy) or not np.isfinite(vn):status='nonfinite';break
  good=good+1 if res<=tol else 0
  if good>=10:status='reached';break
  if r==0 or vn==0:status='stationary';break
  if kind in ('bb','pgm'):
   nxt,theta=competitor(kind,l,theta,s,gy-g,True)
  elif kind=='ad':
   den=2*(l*norm(gy-g)/r)**2-1;nxt=min(l*math.sqrt(2/3+theta),l/math.sqrt(den) if den>0 else math.inf);theta=nxt/l
  else:
   R=0.
   if recycle and vp is not None:R=A*max(0.,(l*norm(vp))**2-r*r)+norm(s+l*vp)**2+2*l*max(0.,float(psiy-psi-dot(vp-g,s)))
   d=float(F-Fy);sec=max(0.,float(dot(gy-g,s))/r**2)
   nxt,W,C,e=update(l,r*r,vn*vn,sec,d,W,C,kind,sigma,policy,R,k);err=max(err,e)
  if not math.isfinite(nxt) or nxt<=0:status='bad-step';break
  x,f,g,psi,F,l,vp=y,fy,gy,psiy,Fy,nxt,v
 a=np.asarray(rs);
 if trace is not None: trace.update(error=a.copy(),step=np.asarray(ls))
 hit=np.flatnonzero(np.maximum.accumulate(a[::-1])[::-1]<=tol)
 return dict(method=name,stable=int(hit[0]+1) if len(hit) else N+1,iterations=len(ls),status=status,final=float(a[-1]),mean_step=np.mean(ls),max_step=max(ls),overdraft=err)
def save(rows,name):pd.DataFrame(rows).to_csv(P/name,index=False)
if __name__=='__main__':
 groups=sys.argv[1:] or ['smooth','extra']
 suffix='_competitors'
 if 'original-cap' in groups:
  groups.remove('original-cap');suffix='_original_cap'
  METHODS=[(f'{name}-1-{policy}',kind,1,policy,recycle) for name,kind,recycle in [('S','s',False),('Endpoint','e',False),('Joint','j',True)] for policy in ('fresh','half','full') if kind!='j' or policy=='full']
 if 'smooth' in groups:
  rows=[]
  for seed,cond,family,scale in itertools.product([2,3],[10,1000],['power1','power3','power5','cosh3','cosh10','cosh25'],[1,1e-4]):
   typ='power' if family.startswith('power') else 'cosh';p=int(family[len(typ):]);z,o,b=problem(50,cond,typ,p,seed);l=init(z,o,b,1,scale)[3]
   for m in METHODS:
    out=smooth(z,o,b,l,m);out.update(seed=seed,cond=cond,family=family,scale=scale,init=l);rows.append(out)
   save(rows,'smooth'+suffix+'.csv')
  print('smooth',len(rows),flush=True)
 for group in [g for g in groups if g!='smooth']:
  rows=[];base=pd.read_csv(P.parent/'joint'/'base'/f'{group}.csv')
  for family,setting,seed,o,prox,pen,x,guess,N,tol,star,beta,nc in instances(group):
   if nc:continue
   sel=base[(base.family==family)&(base.setting==setting)&(base.seed==seed)&(base.method=='AdProxGD')]
   if sel.empty:continue
   l=float(sel.init.iloc[0]);N=int(sel.limit.iloc[0]);tol=float(sel.tol.iloc[0])
   for m in METHODS:
    out=proxsolve(o,prox,pen,x,l,m,N,tol);out['method']='AdaPBB' if m[1]=='bb' else m[0];out.update(seed=seed,setting=setting,family=family,init=l,limit=N,tol=tol);rows.append(out)
    save(rows,group+suffix+'.csv')
   print(group,family,setting,seed,len(rows),flush=True)
