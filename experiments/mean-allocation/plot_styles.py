"""Shared method-specific figure styles (V50)."""
import matplotlib as mpl
# Retain every recorded vertex in the rendered trajectories, including
# oscillations on densely sampled logarithmic axes. No path decimation.
mpl.rcParams.update({'path.simplify': False, 'path.simplify_threshold': 0.0, 'agg.path.chunksize': 0})
styles={'S':('TRAP','C0','-'),'Reserve':('TRAP','C0','-'),'AdProxGD':('AdProxGD','C1','--'),'AdaBB':('AdaBB','C2','-.'),'AdaPBB':('AdaPBB','C2','-.'),'adaPGM':('adaPGM','C3',':'),'AdaGD1':(r'AdaGD$^1$','C4','--'),'AdaGDhalf':(r'AdaGD$^{1/2}$','C5','-.'),'AdaGD0':('AdaGD','C4','--'),'AFFGD':('AFFGD','C5','-.'),'CaCuAdGD':('CaCuAdGD','C6','--')}
# Explicit, method-based ordering: separate the curves that overlap most.
# Dark neutral CaCuAdGD contrasts with blue TRAP; slow AdaGD is muted.
# Purple, orange, green and vermilion distinguish the remaining competitors.
method_colors={'S':'#1F77B4','Reserve':'#1F77B4',
               'AdProxGD':'#D97700','AdaBB':'#00866A','AdaPBB':'#00866A',
               'adaPGM':'#8C3995','AdaGD0':'#777777','AdaGD1':'#777777',
               'AdaGDhalf':'#777777','AFFGD':'#B52A28','CaCuAdGD':'#222222'}
styles={m:(label,method_colors[m],ls) for m,(label,_,ls) in styles.items()}
# Use the same distinct dash patterns in all figure suites. Matplotlib scales
# dash lengths by linewidth; the longest cycle below is 14.2*1.95 pt.
method_dashes={'S':'-', 'AdProxGD':(0,(4,2)), 'AdaBB':(0,(6,2,0.8,2)),
               'adaPGM':(0,(0.8,2)), 'AdaGD0':(0,(10,3)),
               'AFFGD':(0,(6,2,2.5,2)),
               'CaCuAdGD':(0,(5,1.7,0.8,1.7,0.8,1.7,0.8,1.7))}
method_dashes.update({'Reserve':method_dashes['S'],'AdaPBB':method_dashes['AdaBB'], 'AdaGD1':method_dashes['AdaGD0'], 'AdaGDhalf':(0,(3,2,1,2))})
styles={m:(label,col,method_dashes[m]) for m,(label,col,_) in styles.items()}
LINEWIDTH=1.95
LEGEND_KW=dict(frameon=False,handlelength=7,handletextpad=.6,columnspacing=1.0)

