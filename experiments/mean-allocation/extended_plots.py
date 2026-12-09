"""Regenerate all article figures directly from stored observations.
Positive-only panels use logarithmic autoscaling; panels containing zero use
symlog with a stated linear region, so zero is shown without markers or floors.
"""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; F=P.parent.parent/'figures'
F.mkdir(parents=True, exist_ok=True)

def save_figure(fig, filename):
    fig.savefig(F / filename)
    fig.savefig(F / Path(filename).with_suffix('.png'), dpi=200)

plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
from plot_styles import styles, LINEWIDTH, LEGEND_KW
labels={'power1':r'$q$','power3':r'$q^3$','power5':r'$q^5$','cosh3':'Cosh ($a=3$)','cosh10':'Cosh ($a=10$)','cosh25':'Cosh ($a=25$)','l1':r'Quadratic + $\ell_1$','power3-l1':r'$q^3+\ell_1$','power5-l1':r'$q^5+\ell_1$'}
def curve(ax,x,y,m,best=False,smooth=False):
 lab,col,ls=styles[m];x=np.asarray(x);y=np.asarray(y,dtype=float);y[~np.isfinite(y)]=np.nan
 if best:y=np.minimum.accumulate(y)
 # The dashed CaCuAdGD curve remains visible when it overlaps the solid TRAP line.
 z=5 if smooth and m=='CaCuAdGD' else (4 if lab=='TRAP' else 2)
 ax.plot(x,y,label=lab,color=col,ls=ls,lw=LINEWIDTH,zorder=z)
def format_ax(ax,title,xlabel,target,linthresh):
 ax.set_title(title);ax.set_xlabel(xlabel);ax.grid(alpha=.16)
 ys=np.concatenate([l.get_ydata() for l in ax.lines]);ys=ys[np.isfinite(ys)]
 if (ys<=0).any():
  ax.set_yscale('symlog',linthresh=linthresh,linscale=.65)
  ax.set_ylim(bottom=0)
 else:ax.set_yscale('log')
 ax.axhline(target,color='0.55',lw=.6,ls='--');ax.margins(x=.025)
 # The target line may extend the auto-scaled range if it was not reached.
 ax.relim();ax.autoscale_view(scalex=True,scaley=True)
def legend(fig,methods,smooth=False):
 # Matplotlib fills columns top to bottom. TRAP is last, hence alone
 # in the rightmost column when there are seven methods and four columns.
 by_label={line.get_label():line for line in fig.axes[0].lines}
 ordered=[m for m in methods if styles[m][0]!='TRAP']+[m for m in methods if styles[m][0]=='TRAP']
 handles=[by_label[styles[m][0]] for m in ordered]
 leg=fig.legend(handles=handles,loc='upper center',ncol=4,**LEGEND_KW)
 fig.canvas.draw()
 box=leg.get_window_extent(); assert box.x0>=0 and box.x1<=fig.bbox.width
d=pd.concat([pd.read_csv(P/'illustrative_traces.csv'),pd.read_csv(P/'smooth_adagd_traces.csv').query("method == 'AdaGD0'"),pd.read_csv(P/'smooth_affgd_traces.csv'),pd.read_csv(P/'smooth_cacuadgd_traces.csv').query('seed == 2 and cond == 1000')],ignore_index=True)
for suite,shape,fams,methods,target in [('smooth',(2,3),['power1','power3','power5','cosh3','cosh10','cosh25'],['AdProxGD','AdaBB','adaPGM','S','AdaGD0','AFFGD','CaCuAdGD'],1e-8),('composite',(1,3),['l1','power3-l1','power5-l1'],['AdProxGD','AdaPBB','adaPGM','S'],1e-6)]:
 for best in (False,True):
  fig,axes=plt.subplots(*shape,figsize=(7.5,4.65 if suite=='smooth' else 2.8),squeeze=False)
  for ax,fam in zip(axes.flat,fams):
   a=d[(d.suite==suite)&(d.family==fam)]
   for m in methods:
    q=a[a.method==m];curve(ax,q.k,q.error,m,best,smooth=(suite=='smooth'))
   if suite=='smooth':ax.set_xscale('symlog',linthresh=10)
   format_ax(ax,labels[fam],'Iteration',target,target)
  for ax in axes[:,0]:
   ax.set_ylabel(('Best mapping norm' if best else r'$\|x^{k+1}-x^k\|/\lambda_k$') if suite=='composite' else (r'$\min_{i\leq k}(f(x^i)-f_*)$' if best else r'$f(x^k)-f_*$'))
  legend(fig,methods,smooth=(suite=='smooth'));fig.tight_layout(rect=(0,0,1,.84 if suite=='smooth' else .87));save_figure(fig, f'{suite}_{"best" if best else "convergence"}.pdf');plt.close(fig)
# One new gradient per accepted step for linesearch-free methods; AFFGD
# includes all rejected/accepted probes. Common initialization excluded.
fig,axes=plt.subplots(2,3,figsize=(7.5,4.65),squeeze=False)
methods=['AdProxGD','AdaBB','adaPGM','S','AdaGD0','AFFGD','CaCuAdGD']
for ax,fam in zip(axes.flat,['power1','power3','power5','cosh3','cosh10','cosh25']):
 a=d[(d.suite=='smooth')&(d.family==fam)]
 for m in methods:
  q=a[a.method==m];curve(ax,q.oracle_calls if m in ('AFFGD','CaCuAdGD') else q.k,q.error,m,smooth=True)
 ax.set_xscale('symlog',linthresh=10);format_ax(ax,labels[fam],'Gradient evaluations',1e-8,1e-8)
for ax in axes[:,0]:ax.set_ylabel(r'$f(x^k)-f_*$')
legend(fig,methods,smooth=True);fig.tight_layout(rect=(0,0,1,.84));save_figure(fig, 'smooth_gradient_calls.pdf');plt.close(fig)
fams=['logdet','nuclear','curve','entropy'];names={'logdet':'Information matrix','nuclear':'Nuclear-norm completion','curve':'Minimum-length curve','entropy':'Entropy dual','nmf':'Nonnegative matrix factorization'}
methods=['AdProxGD','AdaPBB','adaPGM','Reserve'];target=1e-8
fig,axes=plt.subplots(2,2,figsize=(7.5,5.5))
for ax,fam in zip(axes.flat,fams):
 s=pd.read_csv(P/f'paper_{fam}_summary.csv');d=pd.read_csv(P/f'paper_{fam}_traces.csv');ref=s.reference.iloc[0];den=d.objective.iloc[0]-ref
 for m in methods:
  a=d[d.method==m];err=(a.objective-ref)/den
  # Roundoff-level negative gaps relative to the analytic optimum are displayed as zero.
  if fam=='logdet':
   assert err.min()>=-1e-12;err=err.clip(lower=0)
  curve(ax,a.k,err,m)
 ax.set_xscale('symlog',linthresh=10);format_ax(ax,names[fam],'Accepted iterations',target,1e-12)
for ax in axes[:,0]:ax.set_ylabel('Relative objective gap')
legend(fig,methods);fig.tight_layout(rect=(0,0,1,.93));save_figure(fig, 'paper_convex.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.7,3.05));d=pd.read_csv(P/'paper_nmf_traces.csv');den=d.objective.iloc[0]
for m in methods:
 a=d[d.method==m];curve(ax,a.k,a.objective/den,m)
 if m=='AdaPBB': ax.lines[-1].set_zorder(6)
# A short failed run is visible without an endpoint marker on this scale.
ax.set_xscale('symlog',linthresh=10);format_ax(ax,names['nmf'],'Accepted iterations',target,1e-12);ax.set_ylabel('Relative objective gap');ax.legend(loc="center left",**LEGEND_KW);fig.tight_layout();save_figure(fig, 'paper_nmf.pdf');plt.close(fig)
