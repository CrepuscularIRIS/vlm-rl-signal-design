from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#132e45','axes.labelcolor':'#405770','xtick.color':'#405770','ytick.color':'#405770','pdf.fonttype':42})
c={'I':'#147e85','D':'#ca512e','B':'#314e75','A':'#97a5ba'}
f,axes=plt.subplots(2,2,figsize=(13.3,8.6))
f.subplots_adjust(left=.09,right=.972,bottom=.105,top=.845,wspace=.34,hspace=.46)
f.text(.05,.94,'信用回拨之后，变得最明显的是何时取景、何时停下',weight='bold',size=20)
f.text(.05,.895,'四个模型均训练 51 步   /   九榜 8,296 题   /   同题一次采样   /   单位为百分点或题数',color='#516780')
for a in axes.flat:
    a.grid(axis='y',c='#dde7ee',lw=.8);a.tick_params(length=0,pad=6);a.set_axisbelow(True)
def title(a,s):a.set_title(s,loc='left',pad=12,weight='bold',fontsize=13)
a,b,d,e=axes.flat
title(a,'01    相对 B51，实际至少裁到第 k 刀的比例差')
s=pd.read_csv(O/'survival.csv');s=s[s['sample']=='all'].pivot(index='k',columns='arm',values='share')
a.axhline(0,c=c['B'],lw=1)
for arm,name in [('I','Immediate'),('D','Delay')]:
    a.plot(s.index,100*(s[arm]-s.B),label=name,marker='o',ms=5,c=c[arm],lw=2.3)
a.set_xticks(range(1,12));a.set_ylim(-15,16);a.legend(frameon=False,ncol=2,loc='lower right',fontsize=10)
title(b,'02    D 减 I 的准确率差与图族配对 95% 区间')
v=pd.read_csv(O/'bench_effects.csv');v=v[(v.contrast=='DI')&(v.metric=='acc')].sort_values('diff')
names=dict(zip(sorted(v.bench),['HR 4K','HR 8K','MME','MMMU','O3','Tree','VP-Hard','V*','World']))
b.axvline(0,lw=1,color=c['B'])
for y,(_,r) in enumerate(v.iterrows()):
    b.plot([r.lo,r.hi],[y,y],c='#8eabbd',lw=2); b.plot(r['diff'],y,'o',color=c['D'])
b.set_yticks(range(9),v.bench.map(names));b.set_xlim(-10,10);b.set_xticks([-10,-5,0,5,10])
title(d,'03    训练中的 B0 绝对系数总量，近五步均值')
t=pd.read_csv(O/'training.csv')
for arm,label in [('B','B51'),('I','Immediate'),('D','Delay')]:
    v=t[t.arm==arm];d.plot(v.step,(v.cost_l1/v.n*2048).rolling(5,min_periods=1).mean(),c=c[arm],lw=2.1,label=label)
d.set_xticks([1,10,20,30,40,51]);d.set_ylim(0,19);d.legend(frameon=False,ncol=3,loc='lower left',fontsize=10)
title(e,'04    D 相对 I 的净答对题数，按实际路径拆分')
p=pd.read_csv(O/'partitions.csv')
def val(k,group):
    w=p[(p['sample']==k)&(p.contrast=='DI')&(p.split=='start')];return w.net[w.group.isin(group)].sum()
x=np.arange(3);e.axhline(0,c=c['B'],lw=.9)
for i,(group,j) in enumerate([(['new0'],'I 有裁，D 零裁'),(['both_crop'],'都裁过'),(['both0','old0'],'其他')]):
    y=[val(k,group) for k in ['tables','rest','all']]
    bars=e.bar(x+(i-1)*.23,y,.21,label=j,color=[c['D'],c['I'],'#97a5ba'][i])
    e.bar_label(bars,fmt='%+d',padding=2,fontsize=10)
e.set_xticks(x,['图表文档 535 题','其余 7,761 题','全部 8,296 题']);e.set_ylim(-33,37);e.legend(frameon=False,ncol=3,loc='upper center',fontsize=9)
f.text(.05,.031,'图 03 按每 2,048 条轨迹折算，系数大小不代表梯度强度。图 04 为事后分组，无法据此估计强制增加一次取景的效果。',size=10,color='#526782')
for ext in ['png','pdf']:f.savefig(O/('review.'+ext),dpi=165)
