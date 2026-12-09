import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, math, itertools, csv, time
from pathlib import Path
OUT=Path(__file__).parent; N=5000
METHODS=['AdProxGD','V6DG','V7C','V7','V7R','V7C8']
def problem(n,cond,family,p,seed):
    rng=np.random.default_rng(seed); Q,_=np.linalg.qr(rng.normal(size=(n,n))); z=Q.T@rng.normal(size=n); w=np.geomspace(1/cond,1,n)
    if family=='power':
        z/=np.linalg.norm(z)
        def oracle(x):
            q=float(np.dot(w*x,x))/2; return q**p,p*q**(p-1)*w*x,q
        def beta(x,s,g,q,qn):
            sa=float(np.dot(w*s,s))/2; dq=float(s@(w*x))+sa
            return p*q**(p-1)*sa+dq*dq*sum((j+1)*q**j*qn**(p-2-j) for j in range(p-1))
    else:
        z*=p/np.max(np.abs(z))
        def oracle(x): return float(np.dot(w,2*np.sinh(x/2)**2)),w*np.sinh(x),None
        def beta(x,s,g,q,qn):
            mask=np.abs(s)<.01; sd=np.empty_like(s); v=s[mask]; sd[mask]=v**3*(1/6+v*v*(1/120+v*v/5040)); v=s[~mask]; sd[~mask]=np.sinh(v)-v
            return max(0.,float(np.dot(w,np.cosh(x)*2*np.sinh(s/2)**2+np.sinh(x)*sd)))
    return z,oracle,beta

def init(z,oracle,beta,a,scale):
    f,g,q=oracle(z); l=1/np.linalg.norm(g); tries=0
    while True:
        s=-l*g; y=z+s; fn,gn,qn=oracle(y); b=beta(z,s,g,q,qn); r=float(s@s); tries+=1
        if 2*l*b<=min(1,2*a)*r: break
        l*=.5
    if scale!=1:
        l*=scale; s=-l*g; y=z+s; fn,gn,qn=oracle(y); b=beta(z,s,g,q,qn); r=float(s@s); tries+=1
    return f,g,q,l,tries,y,fn,gn,qn,s,b,r

def run(z,oracle,beta,initial,method,alpha,gamma=2.,eta=.5,delta=.25):
    a=1-alpha; f,g,q,l,tries,y,fn,gn,qn,s,b,r=initial; x=z.copy(); F0=f; l0=l; R1=r; D=0.; S=0.; prev=l*r; theta=1/3; G=np.linalg.norm(g); B=math.inf; th7=1/3; B8=0.; Z8=0.; lastP=None; max_pviolation=0.; max_xi=0.; longest=0; streak=0
    err=[1.,fn/F0]; steps=[l]; Ds=[]; Rs=[]; cases=[]; caps=[]; rels=0; records=0; max_violation=0.; reason='budget'
    for k in range(N-1):
        if err[-1]<=1e-15 and err[-1]*F0<=1e-12: reason='precision'; break
        if r==0 or np.linalg.norm(gn)==0: reason='stationary'; break
        if method=='AdProxGD':
            dg=gn-g; den=max(0.,2*l*l*float(dg@dg)/r-1); ln=min(l*math.sqrt(2/3+theta),l/math.sqrt(den) if den else math.inf); theta=ln/l
        elif method.startswith('V8'):
            oldD=D; D+=2*l*b-r; S+=r; ng=np.linalg.norm(gn)
            A=2.; tau=1/3; nu=.25; d=r/l-b
            if method.startswith('V8Auto'):
                nu=(math.sqrt(6)-2)/2; tau=nu/2; A=1+2*nu
                if '90' in method:
                    a0=.9; nu=1/(2+1/(1-a0*a0)) # overwritten below by exact positive root
                    m=2*(1-a0*a0)/(1+2*(1-a0*a0)+math.sqrt((1+2*(1-a0*a0))**2+4*(1-a0*a0))); nu=m; tau=m/2; A=(a0*a0+nu)/(1-a0*a0)
            if method=='V8AutoSimpleFree': A=1.; tau=1/6; nu=1/3
            Bn=B8+(1-tau)*l if d>=0 else 0.
            fund=(A-nu)*r+2*Bn*d
            frac=0. if method=='V8N' else .5 if method=='V8H' else 1.
            spend=frac*Z8
            if method in ('V8Geo','V8GeoFree','V8GeoNoCurvFree') or method.startswith('V8Auto'):
                spend=Z8/(1+math.sqrt(1+Z8/fund)) if fund>0 else 0.
            elif method=='V8Match': spend=min(Z8,fund)
            ec=math.sqrt((fund+spend)/(1+A))/ng
            R2=max(r,-D,eta*S); rc=math.sqrt(R2)/ng
            curv=a*r/(2*b) if b>0 else math.inf
            if 'NoCurv' in method or (method.startswith('V8Auto') and 'Curv' not in method): curv=math.inf
            growth=math.inf if method.endswith('Free') else gamma*l
            ln=min(ec,growth,curv if method!='V8F' else math.inf,rc if method=='V8R' else math.inf)
            if k==0: ln=min(ln,l)
            P=float(y@y)+A*r+2*(l+B8)*f+Z8
            if lastP is not None:
                max_pviolation=max(max_pviolation,(P-lastP+2*tau*prev_l*prev_f+nu*prev_r)/max(float(z@z),1e-300))
            lastP=P; prev_l=l; prev_f=f; prev_r=r
            Z8=max(0.,Z8+fund-(1+A)*(ln*ng)**2); B8=Bn
            case2=oldD>=a*r
            if k>0:
                cases.append(case2); caps.append(ec<=min(growth,curv if method!='V8F' else math.inf,rc if method=='V8R' else math.inf)); rels+=int(case2)
            streak=streak+1 if case2 else 0; longest=max(longest,streak)
            cur=max(l*r,ln*(D+alpha*r)/a); xi=a*cur/ln-D
            max_xi=max(max_xi,max(0.,alpha*r-xi)/max(R1,S,1e-300)); Ds.append(D); Rs.append(math.sqrt(R2))
        elif method.startswith('V7'):
            oldD=D; D+=2*l*b-r; S+=r; ng=np.linalg.norm(gn)
            A=8. if method=='V7C8' else 2.; tau=1/3; d=r/l-b
            # Exact root of (1+A)*lnew^2*||gn||^2 <= A*r + 2*lnew*max(tau,lnew/l)*d.
            aa=(1+A)*ng*ng; bb=tau*d
            root=math.hypot(bb,math.sqrt(aa*A*r))
            low=(bb+root)/aa if bb>=0 else A*r/(root-bb)
            if low<tau*l: ec=low
            else:
                den=aa-2*d/l
                ec=math.sqrt(A*r/den) if den>0 else math.inf
            growth=l*math.sqrt(1+th7-tau)
            curv=a*r/(2*b) if b>0 else math.inf
            R2=max(r,-D); rc=math.sqrt(R2)/ng
            ln=min(ec,growth,curv if method in ('V7C','V7C8','V7R') else math.inf,rc if method=='V7R' else math.inf)
            if k==0: ln=min(ln,l)
            newth=max(tau,ln/l)
            P=float(y@y)+A*r+2*(1+th7)*l*f
            if lastP is not None:
                max_pviolation=max(max_pviolation,(P-lastP+2*tau*prev_l*prev_f)/max(float(z@z),1e-300))
            lastP=P; prev_l=l; prev_f=f
            case2=oldD>=a*r
            if k>0:
                cases.append(case2); caps.append(ec<=min(growth,curv if method in ('V7C','V7C8','V7R') else math.inf,rc if method=='V7R' else math.inf)); rels+=int(case2)
            streak=streak+1 if case2 else 0; longest=max(longest,streak)
            cur=max(l*r,ln*(D+alpha*r)/a); xi=a*cur/ln-D
            max_xi=max(max_xi,max(0.,alpha*r-xi)/max(R1,S,1e-300)); th7=newth; Ds.append(D); Rs.append(math.sqrt(R2))
        else:
            oldD=D; D+=2*l*b-r; S+=r; ng=np.linalg.norm(gn)
            if method=='V4S': R2=R1
            elif method=='V5DG': R2=max(r,-D)
            else: R2=max(r,eta*S,-D if method=='V6DG' else 0.)
            if method.endswith('G') and ng>2*G:
                G=ng; B=min(B/2,math.sqrt(r)/2); records+=1
            c=min(math.sqrt(R2),B)/ng; curv=a*r/(2*b) if b>0 else math.inf
            if k==0: ln=min(l,c,curv); cur=l*r
            else:
                case2=oldD>=a*r; release=case2 and method.startswith('V6') and D<=delta*S
                if case2 and not release:
                    cur=prev; den=oldD/a-r; hat=min(curv,(prev-l*r)/den if den>0 else math.inf)
                else: cur=l*r; hat=curv
                growth=gamma*l if method in ('V5QG','V6G','V6DG') else math.inf
                ln=min(hat,c,growth)
                if release: cur=max(l*r,ln*(D+alpha*r)/a); rels+=1
                cases.append(case2); caps.append(c<=min(hat,growth))
            xi=a*cur/ln-D; max_violation=max(max_violation,max(0.,alpha*r-xi)/max(R1,S,1e-300)); prev=cur; Ds.append(D); Rs.append(min(math.sqrt(R2),B))
        if not np.isfinite(ln) or ln<=0: reason='invalid'; break
        x=y; f,g,q=fn,gn,qn; l=ln; s=-l*g; y=x+s
        with np.errstate(over='ignore',invalid='ignore'):
            fn,gn,qn=oracle(y); b=beta(x,s,g,q,qn) if method!='AdProxGD' else 0.; r=float(s@s)
        if not np.isfinite(fn) or not np.all(np.isfinite(gn)): reason='overflow'; break
        err.append(fn/F0); steps.append(l)
    e=np.array(err); ls=np.array(steps); row=dict(method=method,init=l0,init_trials=tries,steps=len(e)-1,reason=reason,final=e[-1],case2=np.mean(cases) if cases else 0.,cap=np.mean(caps) if caps else 0.,releases=rels,records=records,violation=max_violation,radius_growth=max(Rs,default=0)/math.sqrt(R1),step_growth=max(ls)/l0,increases=int(np.sum(e[1:]>e[:-1]*(1+1e-12))))
    for t in (1e-4,1e-8,1e-12):
        idx=np.flatnonzero(e<=t); bad=np.flatnonzero(e>t); row[f'hit{t:g}']=int(idx[0]) if len(idx) else N+1; row[f'stay{t:g}']=int(bad[-1]+1) if e[-1]<=t else N+1
    for t in (1e-8,1e-12):
        idx=np.flatnonzero(e*F0<=t); bad=np.flatnonzero(e*F0>t); row[f'abs_hit{t:g}']=int(idx[0]) if len(idx) else N+1; row[f'abs_stay{t:g}']=int(bad[-1]+1) if e[-1]*F0<=t else N+1
    row['F0']=F0; row['potential_violation']=max_pviolation; row['xi_violation']=max_xi; row['longest_case2']=longest
    return row,e,ls,np.array(Rs),np.array(Ds)

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,default=3); p.add_argument('--alpha',type=float,default=.1); p.add_argument('--family',default='all'); p.add_argument('--methods',default=','.join(METHODS)); p.add_argument('--scale',type=float,default=1.); args=p.parse_args(); rows=[]; traces={}; t=time.time()
    for family,ps in [('power',[1,3,5]),('cosh',[3,10,25])]:
        if args.family not in ('all',family): continue
        for n,cond,degree,seed in itertools.product([50,100],[10,100,1000],ps,range(args.seeds)):
            z,o,b=problem(n,cond,family,degree,seed); initial=init(z,o,b,1-args.alpha,args.scale)
            for m in args.methods.split(','):
                row,e,l,R,D=run(z,o,b,initial,m,args.alpha); row.update(family=family,n=n,cond=cond,p=degree,seed=seed,alpha=args.alpha,scale=args.scale); rows.append(row)
                if seed==0 and n==100 and cond==100:
                    key=f'{family}-{degree}-{m}'; traces.update({key+'-err':e,key+'-steps':l,key+'-R':R,key+'-D':D})
        print(family,len(rows),round(time.time()-t,1),flush=True)
    tag=f'{args.family}-a{args.alpha:g}-scale{args.scale:g}'+('-v8' if 'V8' in args.methods else '');
    with open(OUT/f'{tag}.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/f'{tag}.npz',**traces)
if __name__=='__main__':main()
