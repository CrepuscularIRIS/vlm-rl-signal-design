"""Draw report charts. Use a directory of recomputed tables as the first argument."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data'
out=Path(sys.argv[2]) if len(sys.argv)>2 else root/'figures'
out.mkdir(exist_ok=True,parents=True)
ink,muted,grid='#162D45','#4B6175','#DEE7EE'
b,sg,loss='#48658B','#00796E','#B14926'
mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK JP'],'font.size':11,'axes.titlesize':13,
  'axes.titleweight':'bold','axes.titlecolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
  'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,
  'axes.unicode_minus':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def title(f,h,s):
    f.text(.06,.937,h,fontsize=20,weight='bold')
    f.text(.06,.89,s,fontsize=11.5,color=muted)
def export(f,name):
    f.savefig(out/(name+'.png'),dpi=165,facecolor='white')
    plt.close(f)

t=pd.read_csv(root/'data/training.csv')
t['rate']=t.reward*100
t['share']=100*t.n1/t.n
t['mins']=t.step_s/60
f,axes=plt.subplots(3,2,figsize=(12,10))
f.subplots_adjust(left=.075,right=.966,top=.808,bottom=.08,hspace=.59,wspace=.19)
title(f,'51 步训练   /   同批题目下的探索与更新','Qwen3-VL-4B   ·   每题自然采样 8 条，最多 5 刀   ·   竖虚线标出第 16 步   ·   未平滑')
for ax,(k,title_) in zip(axes.flat,[('rate','严格正确率  (%)'),('mean_crops','平均裁图数'),('share','恰好裁一刀的轨迹  (%)'),
        ('entropy_C','裁图次数的经验熵  (nat)'),('entropy_loss','采样响应的负对数似然  (nat)'),('grad_norm','梯度范数')]):
    ax.grid(axis='y',color=grid)
    ax.axvline(16,color='#9BAABB',ls='--',lw=1.1)
    for arm,col in [('B0',b),('SG',sg)]:
        a=t[t.arm==arm]
        ax.plot(a.step,a[k],lw=1.85,color=col)
        ax.scatter(51,a[k].iloc[-1],s=24,color=col)
    ax.set(xlim=(.5,52),xticks=[1,8,16,24,32,40,51])
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_title(title_,loc='left',pad=9)
f.legend([Line2D([],[],color=c,lw=3) for c in [b,sg]],['GRPO + B0','GRPO + B0 + Signed Gold'],frameon=False,
         ncol=2,bbox_to_anchor=(.97,.966),loc='upper right',fontsize=11)
f.text(.07,.018,'横轴为训练步。首步学习率为 0，第 51 步为 192 题，其余各步为 256 题。各点采用当步数据，不能直接当作评测成绩。',color=muted)
export(f,'training')
scores=pd.read_csv(src/'scores.csv')
df=scores.iloc[10:]
def arm(name):
    return df[df.arm==name].set_index('sample')
base,experiment=arm('B51'),arm('SG51')
names=(experiment.micro-base.micro).sort_values(ascending=False).index
f,axes=plt.subplots(1,2,figsize=(12,6.5))
f.subplots_adjust(left=.245,right=.946,top=.754,bottom=.107,wspace=.2)
title(f,'九榜逐题配对   /   加入 Signed Gold 之后','第 51 步   ·   8,296 题   ·   每题最多 11 刀   ·   差值为 SG51 减 B51，正值向右，负值向左')
for ax,k,tit in zip(axes,['micro','crops'],['准确率变化  (百分点)','每题裁图数变化  (刀)']):
    v=(experiment[k]-base[k]).loc[names]
    m=max(abs(v).max(),.1)
    y=np.arange(len(names))
    ax.barh(y,v,height=.46,color=[(sg if a>=0 else loss) if k=='micro' else b for a in v])
    ax.axvline(0,color=ink,lw=.9)
    ax.set_xlim(min(v.min(),0)-.30*m,max(v.max(),0)+.30*m)
    ax.set_yticks(y,[f'{q}   ({base.loc[q,"n"]:,})' for q in names] if k=='micro' else ['']*len(y))
    ax.set_ylim(len(y)-.5,-.5)
    ax.grid(axis='x',color=grid)
    ax.set_title(tit,loc='left',pad=12)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for j,a in enumerate(v):
        ax.text(a+(.026 if a>=0 else -.026)*m,j,f'{a:+.2f}',va='center',ha='left' if a>=0 else 'right',fontsize=10.5)
f.text(.06,.021,'括号内为题数。分榜差异用于描述异质性，未进行多重检验。',color=muted)
export(f,'evaluation')
