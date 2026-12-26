import pandas as pd, numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
fonts={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({'font.family':next((f for f in ['Noto Sans CJK SC','WenQuanYi Zen Hei','Noto Sans CJK JP','SimHei'] if f in fonts),'DejaVu Sans'),'axes.unicode_minus':False})
d=pd.read_csv('timing_control.csv').query('arm=="sameT"')
names=['hrbench_4k','hrbench_8k','mme_lite','mmmu_pro','o3bench','treebench','visualprobe_hard','vstar','worldbench','MACRO']
fmt=['HRBench 4K','HRBench 8K','MME Lite','MMMU-Pro','O3Bench','TreeBench','VP-Hard','V*','WorldBench','九榜等权']
d=d.set_index('bench').loc[names]
x=np.arange(10)[::-1]
fig,(a,b)=plt.subplots(1,2,figsize=(11,6.5),gridspec_kw=dict(width_ratios=[1.4,1]))
fig.subplots_adjust(left=.19,right=.96,bottom=.17,top=.76,wspace=.14)
c0='#435c6a';c1='#007b6b';c2='#cd702c'
for ax in (a,b):
 ax.axhspan(-.46,.46,color='#edf4f0');ax.grid(axis='x',color='#dde4e6',lw=.7);ax.set_axisbelow(True)
 ax.set_ylim(-.6,9.6)
 ax.set_yticks(x);ax.set_yticklabels([]);ax.tick_params(length=0,pad=6,colors='#425963',labelsize=10)
 for s in ax.spines.values():s.set_visible(False)
a.set_yticklabels([f'{t}   ({int(n)})'for t,n in zip(fmt,d.q)])
a.axvline(.5,c='#81909a',linestyle='--',lw=1)
a.hlines(x,d.immediate,d.delay,color='#99bbb5',lw=2)
for key,cl,m,k in [('immediate',c0,'o','即时'),('delay',c1,'o','回拨 25%'),('perm',c2,'x','打乱后刀归属')]:
 a.scatter(d[key],x,c=cl,marker=m,s=48,zorder=4,label=k)
a.set_xlim(.29,.83)
a.legend(loc='lower left',bbox_to_anchor=(-.04,1.01),ncol=3,frameon=False,handletextpad=.2,columnspacing=.8)
a.set_xlabel('同题、总裁数相同的成败对 AUROC',labelpad=10)
b.axvline(0,color='#81909a',linestyle='--',lw=1)
b.hlines(x,d.delay_minus_immediate_lo,d.delay_minus_immediate_hi,color='#648f8b',lw=1.5)
b.scatter(d.delay_minus_immediate,x,color=c1,s=30,zorder=3)
b.set_xlim(-.24,.48)
b.tick_params(labelsize=9);b.set_xticks([-.2,-.1,0,.1,.2,.3,.4]);b.set_title('回拨减即时与 95% 区间',pad=12,fontsize=12)
b.set_xlabel('配对差值',labelpad=10)
fig.text(.04,.928,'SFT 首刀得分与自然终局的关系',fontsize=18,fontweight='bold',color='#15383b')
fig.text(.04,.865,'只比较同一题、总裁数相同且至少裁两刀的轨迹。括号内为可比较题数。',fontsize=11,color='#49656a')
fig.text(.04,.036,'按原图族分榜重采样 5,000 次。第二刀得分含未来信息，这项比较不能证明首刀对第二刀有因果贡献。',color='#54666e',fontsize=10)
fig.savefig('timing.png',dpi=150)
