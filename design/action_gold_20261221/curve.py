"""Rebuild the figure and audit published counts. Python 3, matplotlib, Noto Sans CJK."""
from pathlib import Path
from collections import Counter,defaultdict
import csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
p=Path(__file__).resolve().parent
data=defaultdict(Counter)
sources=defaultdict(Counter)
with (p/'step42.csv').open() as file:
    for row in csv.DictReader(file):
        arm,i,bench=row.pop('arm'),int(row.pop('step')),row.pop('bench')
        counts=Counter({k:int(v) for k,v in row.items()})
        assert counts['n']==counts['answer']+counts['length']+counts['invalid']
        assert 0<=counts['len0']<=counts['length'] and counts['y']<=counts['answer']
        data[arm,i].update(counts)
        if i>=33: sources[arm,bench].update(counts)
steps=range(1,43)
for arm in ['B0','SG','K0','A']:
    assert all(data[arm,i]['n']==2048 for i in steps)
    t=sum((data[arm,i] for i in range(33,43)),Counter())
    print(arm,t, 'accuracy %.3f%%, crops %.3f'%(100*t['y']/t['n'],t['c']/t['n']))
    for b in ('mme','vp','zwz2'):
        c=sources[arm,b]
        print(b,'right %d/%d, length before first crop %d, answer %d'%(c['y'],c['n'],c['len0'],c['answer']))
assert all(data['A',i]['y']<data['B0',i]['y'] for i in range(23,43))
cn=next((x for x in ['Noto Sans CJK JP','Noto Sans CJK SC','WenQuanYi Micro Hei','Microsoft YaHei','PingFang SC'] if x in {f.name for f in font_manager.fontManager.ttflist}),None)
if not cn: raise RuntimeError('Install a Chinese font such as Noto Sans CJK')
dark='#142D41';blue='#146295';orange='#C14623';muted='#4B6378'
plt.rcParams.update({'font.family':[cn],'font.size':12,'text.color':dark,'axes.unicode_minus':False,'xtick.color':muted,'ytick.color':muted})
fig,axes=plt.subplots(2,1,figsize=(10.5,7.7),gridspec_kw={'height_ratios':[1.18,1]})
fig.subplots_adjust(left=.095,right=.97,top=.783,bottom=.145,hspace=.48)
fig.text(.045,.931,'第 23 步起，A 的训练答对率连续 20 步低于 B0',fontsize=19,weight='bold')
fig.text(.045,.878,'每步同一批 256 题，每题 8 条轨迹。上下两图均为训练采样，最多裁 5 次。',fontsize=12,color=muted)
for j,(ax,key,heading,lo,hi,ticks) in enumerate([(axes[0],'y','全部轨迹答对率',53,67,[54,57,60,63,66]),(axes[1],'len0','首次回图前的长度截断率',-.7,18,[0,4,8,12,16])]):
    ax.set_xlim(.75,42.25)
    ax.set_ylim(lo,hi)
    ax.set_xticks([1,5,10,15,20,23,28,33,38,42])
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='y',color='#DFE6ED',lw=.75)
    for s in ax.spines.values():s.set_visible(False)
    ax.tick_params(length=0,pad=6,labelsize=10.5)
    ax.axvspan(32.5,42.25,color='#ECF2F6',zorder=-1)
    ax.axvline(23,color='#718595',ls=(0,(3,3)),lw=1)
    ax.set_title(heading+('  ·  近 5 步滑动平均' if not j else '  ·  逐步原值'),loc='left',fontsize=13,pad=10)
    for k,col,label in [('A',orange,'A   BBox + Source'),('B0',blue,'B0   基线')]:
        ys=[sum(data[k,i][key] for i in range(max(1,t-4),t+1))/min(t,5)/2048*100 if j==0 else data[k,t][key]/2048*100 for t in steps]
        assert min(ys)>lo and max(ys)<hi
        ax.plot(list(steps),ys,color=col,lw=2.35,marker='o',ms=3.3,label=label)
    if not j: ax.legend(frameon=False,ncol=2,loc='lower right',bbox_to_anchor=(1.01,1.009),fontsize=11)
    if j: ax.set_xlabel('训练步',labelpad=4,fontsize=11)
fig.text(.045,.032,'浅色区为第 33–42 步。首轮截断计错，未从分母中剔除。第 51 步九榜评测另报。',fontsize=11,color=muted)
fig.savefig(p/'step42.png',dpi=156,facecolor='white')
