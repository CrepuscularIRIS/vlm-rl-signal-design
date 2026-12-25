import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import os
from matplotlib import font_manager
def font(n,b='Regular'):
    p=os.getenv('CJK_'+b.upper())
    if not p:
        p=next((f.fname for f in font_manager.fontManager.ttflist if 'NotoSansCJK-'+b in f.fname),None)
    if p:return FontProperties(fname=p,size=n)
    return FontProperties(family=['Noto Sans CJK SC','Source Han Sans SC','Microsoft YaHei','PingFang SC','WenQuanYi Zen Hei'],size=n,weight=b.lower())
s=pd.read_csv('summary.csv').set_index('arm')
bench=pd.read_csv('bench.csv').pivot(index='bench',columns='arm',values='delta_pp').loc[:,s.index]
labs=[a+'51' for a in s.index]
fig=plt.figure(figsize=(12.4,6.12),facecolor='#ffffff')
blue='#142e49'
fig.text(.035,.912,'B5  |  仅保留题图和最新裁图，准确率如何变化？',fontproperties=font(19,'Bold'),color=blue)
fig.text(.035,.855,'新配置减去全部裁图可见的原配置，单位为百分点。每个检查点 8,296 题，保留历史文字，整轨最多生成 8,192 token。',fontproperties=font(11),color=blue)
ax=fig.add_axes([.084,.18,.32,.54])
ax.set_title('九榜 Macro 变化与 95% 区间',fontproperties=font(13,'Bold'),pad=19,color=blue)
ax.axvline(0,color='#324858',ls='--',lw=1)
for i,r in enumerate(s.itertuples()):
    c='#166d6a' if r.delta_pp>0 else '#b34a31'
    ax.plot([r.lo_pp,r.hi_pp],[i,i],lw=2.8,color=c,solid_capstyle='round')
    ax.scatter(r.delta_pp,i,color=c,s=72,edgecolor='white',zorder=3)
    ax.text(r.delta_pp,i-.15,f'{r.delta_pp:+.2f}',ha='center',va='bottom',fontsize=11,color=c,fontweight='bold')
ax.set_yticks(range(5),labs,fontsize=11)
ax.set_xlim(-2.5,2.5);ax.set_ylim(4.5,-.73)
ax.tick_params(axis='both',length=0,pad=8,colors=blue)
ax.grid(axis='x',alpha=.12)
for x in ax.spines.values():x.set_visible(False)
h=fig.add_axes([.558,.144,.409,.58])
cmap=LinearSegmentedColormap.from_list('div',['#b64730','#f6dfd3','#f6f8fa','#c4e4dc','#117269'])
h.imshow(bench.values,cmap=cmap,vmin=-6,vmax=6,aspect='auto')
h.set_xticks(range(5),labs,fontsize=11)
h.xaxis.tick_top()
h.set_yticks(range(9),['HRBench 4K','HRBench 8K','MME-Lite','MMMU-Pro','O3Bench','TreeBench','VP-Hard','V*','WorldBench'],fontsize=10)
h.tick_params(axis='both',length=0,pad=7,colors=blue)
for (i,j),v in np.ndenumerate(bench.values):
    h.text(j,i,f'{v:+.2f}' if abs(v)>.001 else '0.00',color='white' if abs(v)>4.1 else blue,fontsize=10.5,ha='center',va='center')
for x in h.spines.values():x.set_visible(False)
fig.text(.035,.042,'左图按榜内图族配对重采样 10,000 次。五个区间均跨过零。右图绿色表示提升，红色表示下降。',fontproperties=font(10),color='#455e74')
fig.savefig('change.png',dpi=155)
