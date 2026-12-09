"""Read benchmark CSVs and write numerical summaries."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'experiments/mean-allocation'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

def read(name):
    return pd.read_csv(DATA / (name + '.csv'))

def select(name, method):
    return read(name).query('method == @method').copy()

def med(d):
    return d.stable.median()

smooth = {'TRAP': select('smooth','S'), 'AdaBB': select('smooth_competitors','AdaBB'),
          'adaPGM': select('smooth_competitors','adaPGM'), 'AdProxGD': select('smooth','AdProxGD'),
          'AdaGD': select('smooth_adagd','AdaGD0'), 'AFFGD': select('smooth_affgd','AFFGD')}
composite = {'TRAP': select('extra','S'), 'AdaPBB': select('extra_competitors','AdaPBB'),
             'adaPGM': select('extra_competitors','adaPGM'), 'AdProxGD': select('extra','AdProxGD')}
for name, suite, keys, count in [('smooth',smooth,['family','seed','cond','scale'],48),
                                  ('composite',composite,['family','seed','setting'],36)]:
    base = suite['TRAP'].set_index(keys).stable
    rows = []
    for method, frame in suite.items():
        vals = frame.set_index(keys).stable
        assert len(vals) == count and vals.index.is_unique and base.index.difference(vals.index).empty
        rows.append({'method':method,'runs':len(vals),'median_stable_iterations':vals.median()})
    pd.DataFrame(rows).to_csv(OUT / (name+'_comparison.csv'),index=False)

rows = [{'method':m,'standard_initial_step':med(d[d.scale == 1]),
         'initial_step_divided_by_10000':med(d[d.scale == 1e-4])} for m,d in smooth.items()]
pd.DataFrame(rows).to_csv(OUT/'initial_step_sensitivity.csv',index=False)
rows = []
for label,m in [('Fresh','S-1-fresh'),('Geometric (TRAP)','S'),('Half','S-1-half'),('Full','S-1-full')]:
    rows.append({'allocation':label, **{suite:med(select(name if m=='S' else name+'_original_cap',m))
                  for name,suite in [('smooth','smooth'),('extra','composite')]}})
pd.DataFrame(rows).to_csv(OUT/'reserve_allocation.csv',index=False)
rows=[]
for m in ['TRAP','Endpoint-1','TRAP-2','Endpoint-2']:
    rows.append({'method':m,'smooth':med(select('doubled_cap/smooth',m)),
                 'composite':med(select('doubled_cap/extra',m))})
pd.DataFrame(rows).to_csv(OUT/'doubled_cap.csv',index=False)
d = read('smooth_cacuadgd')
# Report costs to the stable target separately from costs to full termination.
pd.DataFrame({
    'metric': ['accepted_iterations', 'gradient_evaluations', 'directional_hessian_contractions', 'objective_evaluations'],
    'median_to_stable_target': [d.stable.median(), d.stable_gradient_calls.median(), d.stable_hessian_contractions.median(), d.stable_value_calls.median()],
    'median_to_termination': [d.iterations.median(), d.gradient_calls.median(), d.hessian_contractions.median(), d.value_calls.median()],
}).to_csv(OUT/'cacuadgd.csv', index=False)
rows=[]
for fam in ['logdet','nuclear','curve','entropy','nmf']:
    s=read(f'paper_{fam}_summary'); traces=read(f'paper_{fam}_traces'); ref=s.reference.iloc[0]; den=traces.objective.iloc[0]-ref
    for m,d in traces.groupby('method',sort=False):
        gap=(d.objective-ref)/den
        if fam=='logdet': gap=gap.clip(lower=0)
        hits=d.loc[gap<=1e-8,'k']; stable=d.loc[gap.iloc[::-1].cummax().iloc[::-1]<=1e-8,'k']
        rows.append({'problem':fam,'method':'TRAP' if m=='Reserve' else m,'first_hit':hits.min() if len(hits) else None,
                     'stable_hit':stable.min() if len(stable) else None,'iterations':int(d.k.max()),'status':s.loc[s.method==m,'status'].iloc[0]})
pd.DataFrame(rows).to_csv(OUT/'additional_comparison.csv',index=False)
for f in sorted(OUT.glob('*.csv')):
    print(f'\n{f.name}\n'+pd.read_csv(f).to_string(index=False))
