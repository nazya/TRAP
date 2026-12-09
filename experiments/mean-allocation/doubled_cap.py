"""Matched secant ablation: unit/doubled cap, original/endpoint deposit."""
from check import *
import paper_tasks as pt
M=[('TRAP','s',1,'geo',False),('Endpoint-1','e',1,'geo',False),('TRAP-2','s',2,'geo',False),('Endpoint-2','e',2,'geo',False)]
OUT=P/'doubled_cap';OUT.mkdir(exist_ok=True)
if 'smooth' in sys.argv:
 rows=[]
 for seed,cond,family,scale in itertools.product([2,3],[10,1000],['power1','power3','power5','cosh3','cosh10','cosh25'],[1,1e-4]):
  typ='power' if family.startswith('power') else 'cosh';p=int(family[len(typ):]);z,o,b=problem(50,cond,typ,p,seed);l=init(z,o,b,1,scale)[3]
  for m in M:
   out=smooth(z,o,b,l,m);out.update(seed=seed,cond=cond,family=family,scale=scale,init=l);rows.append(out)
  pd.DataFrame(rows).to_csv(OUT/'smooth.csv',index=False)
 print('smooth',len(rows),flush=True)
if 'extra' in sys.argv:
 rows=[];base=pd.read_csv(P.parent/'joint'/'base'/'extra.csv')
 for family,setting,seed,o,prox,pen,x,guess,N,tol,star,beta,nc in instances('extra'):
  if nc:continue
  sel=base[(base.family==family)&(base.setting==setting)&(base.seed==seed)&(base.method=='AdProxGD')]
  if sel.empty:continue
  l=float(sel.init.iloc[0]);N=int(sel.limit.iloc[0]);tol=float(sel.tol.iloc[0])
  for m in M:
   out=proxsolve(o,prox,pen,x,l,m,N,tol);out.update(seed=seed,setting=setting,family=family,init=l,limit=N,tol=tol);rows.append(out)
  pd.DataFrame(rows).to_csv(OUT/'extra.csv',index=False)
 print('extra',len(rows),flush=True)
if 'paper' in sys.argv:
 rows=[]; traces=[]
 for fam,setting,seed,o,prox,pen,x,guess,N,tol,star,beta,nc in instances('paper'):
  if fam not in pt.SELECT or setting!=pt.SELECT[fam][0] or seed!=2023:continue
  N=pt.SELECT[fam][1];orig=pd.read_csv(P/f'paper_{fam}_summary.csv');l=float(orig.loc[orig.method=='Reserve','initial_step'].iloc[0]);ref=float(orig.reference.iloc[0]); f,g=o(x);F0=f+pen(x)
  for name,kind,alpha,policy,_ in M:
   xx=x.copy();f,g=o(xx);fx=f+pen(xx);W=C=0.;ll=l;hist=[(0,fx,np.nan,ll,C)];status='budget'
   for k in range(N):
    y=prox(xx-ll*g,ll);s=y-xx;r=norm(s);fy,gy=o(y);Fy=fy+pen(y);v=gy-g-s/ll;vn=norm(v);hist.append((k+1,Fy,r/ll,ll,C))
    if not np.isfinite(Fy) or not np.isfinite(vn):status='nonfinite';break
    if r==0 or vn==0:status='stationary';break
    sec=max(0.,float(dot(gy-g,s))/r**2);nxt,W,C,_=update(ll,r*r,vn*vn,sec,float(fx-Fy),W,C,kind,alpha,policy,0.,k)
    if not math.isfinite(nxt) or nxt<=0:status='bad-step';break
    xx,g,fx,ll=y,gy,Fy,nxt
   h=np.array(hist);gap=(h[:,1]-ref)/max(abs(F0-ref),1e-300);hit=np.flatnonzero(np.maximum.accumulate(gap[::-1])[::-1]<=1e-8)
   rows.append(dict(family=fam,method=name,initial_step=l,budget=N,iterations=len(h)-1,status=status,stable=int(hit[0]) if len(hit) else N+1,final_gap=gap[-1],best_gap=min(gap),reference=ref,mean_step=np.mean(h[1:,3])))
   df=pd.DataFrame(h,columns=['k','objective','mapping','step','reserve']);df['method']=name;df['family']=fam;traces.append(df)
   print(fam,name,status,len(h)-1,gap[-1],flush=True)
  pd.DataFrame(rows).to_csv(OUT/'paper.csv',index=False);pd.concat(traces).to_csv(OUT/'paper_traces.csv',index=False)
