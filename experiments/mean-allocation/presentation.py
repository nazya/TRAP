"""Build article tables from unchanged CSVs and replay nine fixed illustrative instances.
Run from any directory: python experiments/mean-allocation/presentation.py
"""
from pathlib import Path
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import check as base
import competitors as comp
P=Path(__file__).resolve().parent; ROOT=P.parent.parent
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
D={f:pd.read_csv(P/(f+'.csv')) for f in ['smooth','extra','smooth_competitors','extra_competitors','smooth_original_cap','extra_original_cap','paper']}
S=pd.concat([D['smooth'],D['smooth_competitors']],ignore_index=True); C=pd.concat([D['extra'],D['extra_competitors']],ignore_index=True)
SM=['power1','power3','power5','cosh3','cosh10','cosh25']; CM=['l1','power3-l1','power5-l1']
labels={'power1':r'$q$','power3':r'$q^3$','power5':r'$q^5$','cosh3':r'Cosh ($a=3$)','cosh10':r'Cosh ($a=10$)','cosh25':r'Cosh ($a=25$)','l1':r'Quadratic + $\ell_1$','power3-l1':r'$q^3+\ell_1$','power5-l1':r'$q^5+\ell_1$'}
def fmt(x,best):
 s=f'{x:g}';return r'\textbf{'+s+'}' if x==best else s
def rows(d,families,methods):
 out=[]
 for fam in families:
  a=d[d.family==fam]; v=[a[a.method==m].stable for m in methods]; assert all(len(x)==len(v[0]) for x in v)
  med=[x.median() for x in v];out.append(' & '.join([labels[fam],str(len(v[0]))]+[fmt(x,min(med)) for x in med])+r' \\')
 return '\n'.join(out)+'\n'
(FIG/'smooth_rows.tex').write_text(rows(S,SM,['AdProxGD','AdaBB','adaPGM','S']))
(FIG/'composite_rows.tex').write_text(rows(C,CM,['AdProxGD','AdaPBB','adaPGM','S']))
# paired counts from matching keys, not row order
for d,keys,methods in [(S,['family','seed','cond','scale'],['AdProxGD','AdaBB','adaPGM','S']),(C,['family','seed','setting'],['AdProxGD','AdaPBB','adaPGM','S'])]:
 q=d[d.method.isin(methods)].pivot(index=keys,columns='method',values='stable');assert not q.isna().any().any()
 print('main',q.median().to_dict(),{m:(int((q.S<q[m]).sum()),int((q.S==q[m]).sum()),int((q.S>q[m]).sum())) for m in methods[:-1]})
for dataset,families in [(S,SM),(C,CM)]:
 print(rows(dataset,families,['AdProxGD','AdaBB' if dataset is S else 'AdaPBB','adaPGM','S']))
(FIG/'variants_smooth.tex').write_text(rows(S,SM,['S','Endpoint-1','Joint-1','Endpoint-1414','Endpoint-155','Joint-155']))
(FIG/'variants_composite.tex').write_text(rows(C,CM,['S','Endpoint-1','Joint-1','Endpoint-1414','Endpoint-155','Joint-155']))
# primary policy ablation, matched on the same instances
ab=[]
for name,m in [('Fresh','S-1-fresh'),('Geometric','S'),('Half','S-1-half'),('Full','S-1-full')]:
 row=[name]
 for g,keys,best in [('smooth',['family','seed','cond','scale'],41),('extra',['family','seed','setting'],22.5)]:
  a=D[g]; b=a[a.method=='S'].set_index(keys).stable
  v=b if m=='S' else D[g+'_original_cap'].query('method==@m').set_index(keys).stable.reindex(b.index)
  assert not v.isna().any();row.extend([fmt(v.median(),best),'--' if m=='S' else f'{(v<b).sum()}/{(v==b).sum()}/{(v>b).sum()}'])
 ab.append(' & '.join(row)+r' \\')
(FIG/'ablation_rows.tex').write_text('\n'.join(ab)+'\n')
# heavy pilot: only matched primary + reference, no aggregate
h=D['paper'].query('method in ["S","AdProxGD"]').pivot(index=['family','setting','seed'],columns='method',values='stable').dropna(); heavy=[]
for (fam,setting,seed),r in h.iterrows():
 lab={'curve':'Curve fitting','entropy':'Entropy','logdet':'Log-det'}[fam]; vals=[r.AdProxGD,r.S];heavy.append(' & '.join([lab,setting.replace('x',r'$\times$')]+[fmt(v,min(vals)) for v in vals])+r' \\')
(FIG/'heavy_rows.tex').write_text('\n'.join(heavy)+'\n')
# Deterministic selection: high condition number, first seed, standard smooth initialization;
# composite: largest dimension and highest condition number, first seed. No result-based selection.
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
from plot_styles import styles, LINEWIDTH, LEGEND_KW
traces=[]; replay=[]
def plot(ax,trace,m,start):
 label,col,ls=styles[m]; a=trace['error']; y=np.where(a>0,a,np.nan);ax.semilogy(np.arange(start,start+len(y)),y,label=label,color=col,ls=ls,lw=LINEWIDTH,zorder=4 if m=='S' else 2)
def verify(row,out,trace,group,fam,m,start):
 assert len(row)==1
 replay.append(dict(suite=group,family=fam,method=m,stored_stable=int(row.stable.iloc[0]),replay_stable=out['stable'],stored_iterations=int(row.iterations.iloc[0]),replay_iterations=out['iterations'],status=out['status']))
 traces.extend(dict(suite=group,family=fam,method=m,k=k,error=float(v)) for k,v in enumerate(trace['error'],start))
fig,axes=plt.subplots(2,3,figsize=(7.5,4.65),sharey=False)
for ax,fam in zip(axes.flat,SM):
 typ='power' if fam.startswith('power') else 'cosh'; p=int(fam[len(typ):]);z,o,b=base.problem(50,1000,typ,p,2);l=base.init(z,o,b,1,1)[3]
 for m in ['AdProxGD','AdaBB','adaPGM','S']:
  driver=base if m in ['S','AdProxGD'] else comp; spec=next(t for t in driver.METHODS if t[0]==m);trace={};out=driver.smooth(z,o,b,l,spec,trace=trace);row=S.query('family==@fam and seed==2 and cond==1000 and scale==1 and method==@m');verify(row,out,trace,'smooth',fam,m,0);plot(ax,trace,m,0)
 ax.axhline(1e-8,color='0.55',lw=.65);ax.set_title(labels[fam]);ax.set_xlabel('Iteration');ax.grid(alpha=.16)
for ax in axes[:,0]:ax.set_ylabel(r'$f(x^k)-f_*$')
handles,lab=axes[0,0].get_legend_handles_labels();fig.legend(handles,lab,loc='upper center',ncol=4,**LEGEND_KW);fig.tight_layout(rect=(0,0,1,.92));fig.savefig(FIG/'smooth_convergence.pdf');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(7.5,2.6))
lookup=pd.read_csv(P.parent/'joint'/'base'/'extra.csv')
for fam,setting,seed,o,prox,pen,x,guess,N,tol,star,beta,nc in base.instances('extra'):
 if seed!=2023 or setting!='100, kappa=1000':continue
 ax=axes[CM.index(fam)]; row0=lookup.query('family==@fam and setting==@setting and seed==@seed and method=="AdProxGD"');l=float(row0.init.iloc[0]);N=int(row0.limit.iloc[0]);tol=float(row0.tol.iloc[0])
 for m in ['AdProxGD','AdaPBB','adaPGM','S']:
  driver=base if m in ['S','AdProxGD'] else comp;spec=next(t for t in driver.METHODS if t[0]==('AdaBB' if m=='AdaPBB' else m));trace={};out=driver.proxsolve(o,prox,pen,x,l,spec,N,tol,trace=trace);row=C.query('family==@fam and seed==@seed and setting==@setting and method==@m');verify(row,out,trace,'composite',fam,m,1);plot(ax,trace,m,1)
 ax.axhline(tol,color='0.55',lw=.65);ax.set_title(labels[fam]);ax.set_xlabel('Iteration');ax.grid(alpha=.16)
axes[0].set_ylabel(r'$\|x^{k+1}-x^k\|/\lambda_k$');handles,lab=axes[0].get_legend_handles_labels();fig.legend(handles,lab,loc='upper center',ncol=4,**LEGEND_KW);fig.tight_layout(rect=(0,0,1,.88));fig.savefig(FIG/'composite_convergence.pdf');plt.close(fig)
pd.DataFrame(traces).to_csv(P/'illustrative_traces.csv',index=False);pd.DataFrame(replay).to_csv(P/'illustrative_replay.csv',index=False); print(pd.DataFrame(replay).to_string(index=False))

# Refresh generated table blocks inside article sources.
import re
for f in [ROOT/'sections'/'experiments.tex', ROOT/'appendix'/'experiments.tex']:
 if f.exists():
  src=f.read_text();src=re.sub(r'% BEGIN GENERATED (figures/[^\n]+)\n.*?% END GENERATED \1',lambda m: '% BEGIN GENERATED '+m[1]+'\n'+(ROOT/m[1]).read_text().rstrip()+'\n% END GENERATED '+m[1],src,flags=re.S);f.write_text(src)
