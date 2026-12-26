from audit import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
def get(n):return pd.read_csv(D/(n+'.csv'))
s=get('selection').query('panel=="MC" and target=="strict"').set_index('method')
r=get('results');g=get('g8').query('arm=="two" and sub=="all" and method=="Signed" and ref=="K0"').set_index('run')
fig,ax=plt.subplots(1,2,figsize=(11,3.55));fig.subplots_adjust(left=.106,right=.976,bottom=.23,top=.71,wspace=.52)
ink='#142f43'
def label(x,y,v,sz):fig.text(x,y,v,fontproperties=fp,fontsize=sz,color=ink)
label(.023,.86,'哪些窗口出现延迟改善？',15)
label(.551,.86,'回拨 25% 后，前刀分数更能区分什么？',15)
label(.023,.754,'按正向转入量排序  ·  541 个选择题窗口',10)
label(.551,.754,'正负均回拨  ·  与即时差分做配对比较',10)
def draw(a,rows,lim,ref,caption,ticks):
 a.set_xlim(*lim);a.set_ylim(len(rows)-.45,-.55);a.set_xticks(ticks)
 a.axvline(ref,color='#8d9eab',ls='--',lw=1)
 a.grid(axis='x',alpha=.17);a.set_axisbelow(True)
 for i,(name,c,l,h) in enumerate(rows):
  col='#086e70' if l>ref else '#ad5528'
  a.hlines(i,l,h,color=col,lw=2)
  a.scatter([c],[i],s=58,color=col,edgecolor='white',zorder=4)
  a.text(lim[1],i,format(c,'.3f' if ref else '+.3f'),va='center',ha='right',fontsize=10,color=ink)
 a.set_yticks(range(len(rows)),[r[0] for r in rows],fontproperties=fp)
 a.tick_params(length=0,colors=ink,pad=6)
 for v in a.spines.values():v.set_visible(False)
 a.set_xlabel(caption,fontproperties=fp,color=ink)
draw(ax[0],[(name,*s.loc[k,['auc','lo','hi']]) for name,k in [('前平后升','inGate'),('只回正值','inPositive'),('软回拨','inSoft')]],(.44,.82),.5,'AUROC',[.45,.50,.55,.60,.65,.70,.75])
right=[]
for n,p,t in [('当刀重答','MC','now'),('两刀重答','MC','end'),('K8 终局','K8_raw','two')]:
 v=r.query('panel==@p and target==@t and method=="Signed"').iloc[0]
 right.append((n,v.delta,v.dlo,v.dhi))
for k in ['SG','K0']:right.append((k+'51 终局' if k=='SG' else 'K0 终局',*g.loc[k,['diff','dlo','dhi']]))
draw(ax[1],right,(-.04,.217),0,'AUROC 变化',[0,.05,.10,.15])
label(.023,.025,'横线为按原图家族重采样的 95% 区间。终局按同起点比较。所有分数均在回图后计算。',9)
fig.savefig(D/'overview.png',dpi=155)
