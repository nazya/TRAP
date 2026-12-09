import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np, pandas as pd, time, math
from scipy.linalg import eigh, svd
from pathlib import Path
P=Path(__file__).parent
A0=np.sqrt(6)-1; nu=(np.sqrt(6)-2)/2; tau=nu/2

def norm(x): return np.linalg.norm(x.ravel())
def dot(x,y): return np.sum(x*y,dtype=np.longdouble)
def soft(x,t): return np.sign(x)*np.maximum(abs(x)-t,0)
def solve(oracle,prox,penalty,x0,step,method,N,tol,star=None,curvature=None,nonconvex=False):
    x=x0.copy(); f,g=oracle(x); F=f+penalty(x); F0=F; W=C=0.; theta=1/3; start=time.perf_counter(); hist=[]; resets=0; active=0; status='budget'; first=None; good=0; negbeta=0; l=step
    for k in range(N):
        y=prox(x-l*g,l); s=y-x; r=norm(s); fy,gy=oracle(y); Fy=fy+penalty(y); res=r/l; v=gy-g-s/l; vn=norm(v)
        hist.append((k+1,float(Fy),res,vn,l,float(C)))
        if not np.isfinite(Fy) or not np.isfinite(vn): status='nonfinite';break
        if res<=tol:
            if first is None: first=k+1
            good+=1
        else: good=0
        if good>=10: status='reached';break
        if r==0 or vn==0:
            status='stationary';break
        if method=='AdProxGD':
            L=norm(gy-g)/r; h=2*(l*L)**2-1
            nxt=min(l*np.sqrt(2/3+theta),l/np.sqrt(h) if h>0 else np.inf); theta=nxt/l
        else:
            beta=curvature(x,y,g,gy,f,fy) if curvature else fy-f-dot(g,s)
            if beta<0: negbeta+=1
            beta=max(0.,float(beta)); d=float(-dot(g,s)-beta) if curvature and getattr(curvature,"__name__","")=="beta" and nonconvex=="diagnostic" else float(F-Fy)
            if d>=0: W+=(1-tau)*l
            else: W=0.; resets+=1
            U=(A0-nu)*r*r+2*W*d
            cap=np.sqrt(np.sqrt(U)*np.sqrt(U+C)/(1+A0))/vn
            cur=r*r/(2*beta) if beta>0 else np.inf
            nxt=min(cur,cap)
            if k==0: nxt=min(nxt,l)
            active+=cap<=cur
            C=max(0.,C+U-(1+A0)*(nxt*vn)**2)
        if not np.isfinite(nxt) or nxt<=0:status='bad_step';break
        x,f,g,F,l=y,fy,gy,Fy,nxt
    a=np.array(hist); hits=np.flatnonzero(a[:,2]<=tol); stable=np.flatnonzero(np.maximum.accumulate(a[::-1,2])[::-1]<=tol)
    if status=='stationary' and res<=tol: status='reached'
    out=dict(method=method,iterations=len(a),first_res=int(a[hits[0],0]) if len(hits) else None,stable_res=int(a[stable[0],0]) if len(stable) else None,final_res=a[-1,2],final_v=a[-1,3],final_obj=a[-1,1],initial_obj=float(F0),seconds=time.perf_counter()-start,status=status,init=step,resets=resets,bank_active=active,negative_beta=negbeta,tol=tol,limit=N)
    if star is not None:
        gaps=a[:,1]-star; out['final_gap']=gaps[-1]; out['best_gap']=min(gaps); hits=np.flatnonzero(gaps<=1e-8);out['first_gap8']=int(a[hits[0],0]) if len(hits) else None
    return out,a

def instances(group):
  for seed in [2023,2024]:
    rng=np.random.default_rng(seed)
    if group in ('paper','extended','diagnostic'):
      for n,m in [(200,50),(500,50)]:
        w=rng.normal(size=n); A=rng.normal(size=(m,n)); b=A@w; Pm=A.T@np.linalg.inv(A@A.T)
        prox=lambda x,l:x-Pm@(A@x-b)
        def oracle(x):
          z=np.diff(x,prepend=0); h=np.sqrt(1+z*z); t=z/h; g=t.copy();g[:-1]-=t[1:];return np.sum(h-1,dtype=np.longdouble),g
        def beta(x,y,*args):
          z=np.diff(x,prepend=0); u=np.diff(y,prepend=0); h=np.sqrt(1+z*z); j=np.sqrt(1+u*u); d=u-z;return np.sum(d*d*(1-((z+u)/(h+j))**2)/(2*h))
        yield 'curve',f'{m}x{n}',seed,oracle,prox,lambda x:0.,prox(rng.random(n),1),.001,1700,1e-6,None,beta,False
      for m,n in ([(500,100),(100,500)] if group=='extended' else [(500,100)]):
        A=rng.normal(size=(m,n)); w=rng.random(n);w/=sum(w); b=A@w
        def oracle(y):
          a=y[:-1]; z=-1-y[-1]-A.T@a; e=np.exp(z);g=np.r_[b-A@e,1-sum(e)];return dot(b,a)+y[-1]+np.sum(e,dtype=np.longdouble),g
        def prox(y,l):return np.r_[np.maximum(y[:-1],0),y[-1]]
        def beta(x,y,*args):
          z=-1-x[-1]-A.T@x[:-1];d=-(y[-1]-x[-1])-A.T@(y[:-1]-x[:-1]); small=abs(d)<1e-4; r=np.expm1(d)-d;r[small]=d[small]**2*(.5+d[small]/6+d[small]**2/24);return np.dot(np.exp(z),r)
        yield 'entropy',f'{m}x{n}',seed,oracle,prox,lambda x:0.,np.zeros(m+1),.001,10000,1e-6,None,beta,False
      for n,lb,ub,M in [(50,.1,1000,100),(100,.1,10,50)]:
        y=rng.normal(size=n)*10; Y0=y+rng.normal(size=(M,n));Y=Y0.T@Y0/M
        def oracle(X):
          ev,V=eigh(X,check_finite=False); return -np.sum(np.log(ev),dtype=np.longdouble)+dot(X,Y),Y-(V*(1/ev))@V.T
        def prox(X,l):
          e,V=eigh(X,check_finite=False);return (V*np.clip(e,lb,ub))@V.T
        e,V=eigh(Y);opt=(V*np.clip(1/np.maximum(e,1e-300),lb,ub))@V.T;star=float(oracle(opt)[0]);
        yield 'logdet',f'{n}, upper={ub}',seed,oracle,prox,lambda x:0.,np.eye(n)*lb,.001,3500,1e-7,star,None,False
      # convex paper formulation and actual rank-constrained code, smaller and published n=100
      for n in ([100,200] if group=='extended' else [100]):
        r=20; D=rng.normal(size=(n,r))@rng.normal(size=(r,n)); mask=np.zeros(n*n,bool);mask[rng.integers(0,n*n,int(.2*n*n))]=True;mask=mask.reshape(n,n)
        def oracle(X):
          G=np.where(mask,X-D,0.);return .5*dot(G,G),G
        def nuclear(X,l):
          V,e,Ut=svd(X,full_matrices=False,check_finite=False);cs=np.cumsum(e); j=np.flatnonzero(e>(cs-r)/np.arange(1,len(e)+1)); t=max(0,(cs[j[-1]]-r)/(j[-1]+1)) if len(j) else 0.;return (V*np.maximum(e-t,0.))@Ut
        def rank(X,l):
          V,e,Ut=svd(X,full_matrices=False,check_finite=False);return (V[:,:r]*e[:r])@Ut[:r]
        X=rng.normal(size=(n,n));X[mask]=D[mask]
        def beta(x,y,*args): return .5*norm((y-x)[mask])**2
        yield 'nuclear',f'{n}, radius={r}',seed,oracle,nuclear,lambda x:0.,nuclear(X,1),1.,1700,1e-6,None,beta,False
        yield 'rank',f'{n}, rank={r}',seed,oracle,rank,lambda x:0.,rank(X,1),1.,(1700 if n==100 else 500),1e-6,0.,beta,True
      n=100;r=30;D=np.maximum(rng.normal(size=(n,r)),0)@np.maximum(rng.normal(size=(n,r)),0).T
      def oracle(X):
        U,V=X;R=U@V.T-D;return .5*dot(R,R),np.stack([R@V,R.T@U])
      yield 'nmf','100x100, rank=30',seed,oracle,lambda x,l:np.maximum(x,0),lambda x:0.,rng.random((2,n,r)),.01,3500,1e-5,0.,None,True
    else:
      for n in [50,100]:
       for cond in [10,100,1000]:
        Q,_=np.linalg.qr(rng.normal(size=(n,n))); H=(Q*np.geomspace(1/cond,1,n))@Q.T; xstar=rng.normal(size=n);xstar[rng.random(n)<.7]=0; mu=.05; u=np.sign(xstar); u[xstar==0]=rng.uniform(-.8,.8,sum(xstar==0)); b=H@xstar+mu*u
        def oracle(x):return .5*dot(x,H@x)-dot(b,x),H@x-b
        def beta(x,y,*args):s=y-x;return .5*dot(s,H@s)
        pen=lambda x:mu*np.sum(abs(x));star=float(oracle(xstar)[0]+pen(xstar)); x=rng.normal(size=n)
        yield 'l1',f'{n}, kappa={cond}',seed,oracle,lambda x,l:soft(x,l*mu),pen,x,1/np.sqrt(2),5000,1e-6,star,beta,False
        # box-constrained powers, shifted so origin optimum; nonzero l1
        for p in [3,5]:
          def oracle(x):z=H@x; q=.5*dot(x,z);return q**p,np.asarray(p*q**(p-1)*z,dtype=float)
          pen=lambda x: .01*np.sum(abs(x)); yield f'power{p}-l1',f'{n}, kappa={cond}',seed,oracle,lambda x,l:soft(x,l*.01),pen,x,.001,5000,1e-6,0.,None,False

def run(group):
 rows=[]; tracks={}
 if (P/f'{group}.csv').exists():
  rows=pd.read_csv(P/f'{group}.csv').to_dict('records');tracks=dict(np.load(P/f'{group}-traces.npz'))
 for family,setting,seed,oracle,prox,pen,x,guess,N,tol,star,beta,nc in instances(group):
    if group=='extended' and not ((family=='entropy' and setting=='100x500') or (family in ['nuclear','rank'] and setting.startswith('200,'))):continue
    if group=='diagnostic' and family!='logdet':continue
    if group=='diagnostic':
      N=10000
      def beta(x,y,*args):
        e,V=eigh(x,check_finite=False); H=V.T@(y-x)@V; z=eigh(H/np.sqrt(e[:,None]*e[None,:]),eigvals_only=True,check_finite=False); small=abs(z)<1e-4; v=z-np.log1p(z);v[small]=z[small]**2*(.5-z[small]/3+z[small]**2/4);return sum(v)

    # common safe halving; one additional check for actual objective descent, only initialization
    l=guess; f,g=oracle(x);F=f+pen(x); trials=0
    while True:
      y=prox(x-l*g,l);fy,gy=oracle(y);s=y-x; rr=norm(s)**2; b=beta(x,y,g,gy,f,fy) if beta else fy-f-dot(g,s);trials+=1
      if np.isfinite(fy) and (2*l*max(0,b)<=rr+1e-25) and fy+pen(y)<=F+1e-12:break
      l*=.5
      if trials>80:raise ValueError('init failure')
    for method in ['AdProxGD','ProxV10']:
      if any(z['family']==family and z['setting']==setting and z['seed']==seed and z['method']==method for z in rows):continue
      result,history=solve(oracle,prox,pen,x,l,method,N,tol,star,beta,"diagnostic" if group=="diagnostic" else nc);result.update(family=family,setting=setting,seed=seed,init_trials=trials,nonconvex=nc); rows.append(result);tracks[f'{family}-{setting}-{seed}-{method}']=history
      print(family,setting,seed,method,result['first_res'],result['stable_res'],result['final_res'],result['status'],flush=True)
    pd.DataFrame(rows).to_csv(P/f'{group}.csv',index=False);np.savez_compressed(P/f'{group}-traces.npz',**tracks)
if __name__=='__main__':
 import sys;run(sys.argv[1])
