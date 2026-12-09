"""New matched runs on paper-inspired instances; not an exact Julia replay."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,math,time
from pathlib import Path
import numpy as np,pandas as pd
import competitors as comp
from proxbase import instances,norm,dot
P=Path(__file__).resolve().parent
SELECT={'curve':('50x500',1800),'entropy':('500x100',3500),'logdet':('100, upper=10',2500),'nuclear':('100, radius=20',800),'nmf':('100x100, rank=30',3000)}
def solve(o,prox,pen,x,l,m,N):
 x=x.copy();f,g=o(x);F=f+pen(x);W=C=0.;theta=1/3 if m=='AdProxGD' else 1.;hist=[(0,float(F),np.nan,l,C)];status='budget';start=time.perf_counter()
 for k in range(N):
  y=prox(x-l*g,l);s=y-x;r=norm(s);fy,gy=o(y);Fy=fy+pen(y);v=gy-g-s/l;vn=norm(v)
  hist.append((k+1,float(Fy),r/l,l,C))
  if not np.isfinite(Fy) or not np.isfinite(vn):status='nonfinite';break
  if r==0 or vn==0:status='stationary';break
  dg=gy-g
  if m=='Reserve':
   sec=max(0.,float(dot(dg,s))/r**2);nxt,W,C,_=comp.update(l,r*r,vn*vn,sec,float(F-Fy),W,C,'s',1,'geo',0.,k)
  elif m=='AdProxGD':
   den=2*(l*norm(dg)/r)**2-1;nxt=min(l*math.sqrt(2/3+theta),l/math.sqrt(den) if den>0 else math.inf);theta=nxt/l
  else:nxt,theta=comp.competitor('bb' if m=='AdaPBB' else 'pgm',l,theta,s,dg,True)
  if not math.isfinite(nxt) or nxt<=0:status='bad-step';break
  x,f,g,F,l=y,fy,gy,Fy,nxt
 return np.array(hist),status,time.perf_counter()-start

def run(name):
 for fam,setting,seed,o,prox,pen,x,guess,N,tol,star,beta,nc in instances('paper'):
  if fam!=name or setting!=SELECT[name][0] or seed!=2023:continue
  N=SELECT[name][1];l=guess;f,g=o(x);F=f+pen(x);trials=0
  while True:
   y=prox(x-l*g,l);fy,gy=o(y);s=y-x;rr=norm(s)**2;b=beta(x,y,g,gy,f,fy) if beta else fy-f-dot(g,s);trials+=1
   if np.isfinite(fy) and 2*l*max(0,b)<=rr+1e-25 and fy+pen(y)<=F+1e-12:break
   l*=.5
   if trials>80:raise RuntimeError('initialization failed')
  rows=[];summary=[]
  for m in ['AdProxGD','AdaPBB','adaPGM','Reserve']:
   h,status,seconds=solve(o,prox,pen,x,l,m,N);df=pd.DataFrame(h,columns=['k','objective','mapping','step','reserve']);df['k']=df.k.astype(int);df['method']=m;df['family']=name;rows.append(df)
   summary.append(dict(family=name,setting=setting,seed=seed,method=m,initial_step=l,init_trials=trials,budget=N,iterations=len(h)-1,status=status,seconds=seconds,final_obj=h[-1,1],best_obj=np.nanmin(h[:,1]),final_mapping=h[-1,2],reference=star,reference_type='exact' if star is not None else 'best observed'))
   print(name,m,status,len(h)-1,h[-1,1],h[-1,2],flush=True)
  d=pd.concat(rows);z=pd.DataFrame(summary)
  if star is None:star=float(d.objective.min());z['reference']=star
  z['relative_best_gap']=(z.best_obj-star)/max(abs(float(F)-star),1e-300)
  d.to_csv(P/f'paper_{name}_traces.csv',index=False);z.to_csv(P/f'paper_{name}_summary.csv',index=False);return
 raise ValueError(name)
if __name__=='__main__':
 for name in sys.argv[1:] or SELECT:run(name)
