"""python plot.py   # WenQuanYi Micro Hei, matplotlib, pandas, numpy"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
F=D/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['WenQuanYi Micro Hei','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.edgecolor':'#dbe3ea','axes.unicode_minus':False,'text.color':'#18314a','axes.labelcolor':'#18314a','xtick.color':'#506479','ytick.color':'#506479',
 'xtick.major.size':0,'ytick.major.size':0,'axes.titlesize':13,'font.size':10,'pdf.fonttype':42,'axes.titleweight':'bold'})
C={'B0':'#838f9f','immediate':'#2362b7','delay':'#da5727','diff':'#007e76'}
T=pd.concat([pd.read_csv(D/'data'/p) for p in ['b0.csv','training.csv','training_diff.csv'][:2]])
U=pd.read_csv(D/'data/training_diff.csv').assign(arm='diff')
def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(F/(name+'.'+ext),dpi=175,facecolor='white',metadata={'Creator':'Pair credit log','CreationDate':None} if ext=='pdf' else {})
    plt.close(fig)
def grid(name,title,params,keys,footer):
    fig,axs=plt.subplots(2,2,figsize=(13,7.7))
    fig.subplots_adjust(left=.073,right=.975,top=.795,bottom=.135,wspace=.201,hspace=.44)
    fig.text(.035,.924,title,fontsize=19,weight='bold')
    labels={'B0':'B0 对照','delay':'Delay  25 / 75','immediate':'Immediate  0 / 100','diff':'Delay 减 Immediate'}
    fig.legend([Line2D([0],[0],color=C[k],lw=2.7)for k in keys],[labels[k] for k in keys],ncol=len(keys),loc='upper right',bbox_to_anchor=(.985,.976),frameon=False)
    fig.text(.036,.867,'横轴为训练步数  ·  细线是逐步原值，粗线为最近 5 步均值  ·  虚线标出两组实验在第 8 步后的续训位置',color='#536981',fontsize=10.5)
    for ax,(field,caption,scale,series) in zip(axs.flat,params,strict=True):
        ax.set_title(caption,loc='left',pad=8)
        ax.set_xticks([1,8,16,24,32,40,51]);ax.set_xlim(.5,51.5)
        ax.grid(axis='y',color='#e2eaf1',lw=.8);ax.set_axisbelow(True)
        ax.axvline(8.5,ls='--',color='#b4bcc4',lw=1)
        if series==['diff']:ax.axhline(0,color='#566471',lw=.9)
        for k in series:
            x=U if k=='diff' else T[T.arm==k]
            y=x[field]*scale
            ax.plot(x.step,y,color=C[k],lw=1,alpha=.36)
            ax.plot(x.step,y.rolling(5,min_periods=1).mean(),color=C[k],lw=2.05)
    fig.text(.036,.041,footer,fontsize=10,color='#536981')
    save(fig,name)
key=['B0','immediate','delay'];two=key[1:];delta=['diff']
grid('training','训练表现与两臂差值',[
 ('reward','训练正确率 Y  ·  %',100,key),('mean_crops','平均裁图数  ·  训练上限 5',1,key),
 ('reward','正确率差  ·  百分点',100,delta),('mean_crops','平均裁图数差  ·  刀 / 条',1,delta)],key+delta,
 '每臂 103,936 条自然轨迹。第 51 步有 1,536 条，其余每步 2,048 条。曲线只展示训练批次，九榜评测单独报告。')
grid('entropy','采样负对数似然与裁图次数熵',[
 ('entropy_loss','actor/entropy_loss  ·  采样 NLL（nat）',1,key),('entropy_loss','采样 NLL 差  ·  nat',1,delta),
 ('entropy_C','全批裁图次数熵 H(C)  ·  nat',1,key),('entropy_C_given_q','同题 8 抽的平均裁图次数熵  ·  nat',1,two)],key+delta,
 '采样 NLL 由训练器记录。下排两项从裁图次数频数计算，分别描述题目混合后及同题内的分散程度。历史 B0 缺同题频数。')
T['selected_pct']=100*T.selected/T.eligible
T['per_selected']=T.process_tokens/T.selected
T['mixed_pct']=T.mixed*8/T.n*100
grid('credit','过程信用供给与优化诊断',[
 ('mixed_pct','混合组占比  ·  %',1,key),('selected_pct','候选轨迹中命中首对的比例  ·  %',1,two),
 ('per_selected','每条命中轨迹的写入 token 数',1,two),('grad_norm','Actor 梯度范数',1,key)],key,
 '筛选范围为混合组内至少两刀的有效成功轨迹。每条命中轨迹的名义增量之和为 1，分布在不同数量的 token 上。')
df=pd.read_csv(D/'data/paired_diff.csv').query('reference=="immediate" and benchmark!="Micro"').sort_values('delta_pp',ascending=False)
df=pd.concat([df[df.benchmark!='Macro'],df[df.benchmark=='Macro']])
names=dict(hrbench_4k='HRBench 4K',hrbench_8k='HRBench 8K',treebench='TreeBench',mmmu_pro='MMMU-Pro',vstar='V*',worldbench='WorldBench',mme_lite='MME-Lite',o3bench='O3Bench',visualprobe_hard='VisualProbe Hard',Macro='九榜 Macro')
fig,axs=plt.subplots(1,2,figsize=(12.8,6.9))
fig.subplots_adjust(left=.17,right=.973,top=.775,bottom=.13,wspace=.16)
fig.text(.035,.918,'回拨 25% 的信用后，各榜正确率和裁图数如何变化？',fontsize=18,weight='bold')
fig.text(.035,.86,'Delay 减 Immediate  ·  第 51 步  ·  同一批 8,296 题  ·  正确率 3 榜升、1 榜持平、5 榜降',fontsize=11,color='#536981')
for j,(ax,f,s,title) in enumerate(zip(axs,['delta_pp','delta_crops'],['pp','crops'],['正确率差（百分点）','平均裁图数差（刀 / 题）'])):
    ax.set_title(title,loc='left',pad=12)
    ax.set_yticks(range(10),[names[b]for b in df.benchmark] if not j else ['']*10)
    ax.set_ylim(9.6,-.55);ax.set_xlim(*[(-11.5,16),(-2.3,1.65)][j])
    ax.set_xticks([[-10,-5,0,5,10],[-2,-1.5,-1,-.5,0,.5,1]][j])
    ax.axhspan(8.52,9.5,color='#edf3fa')
    ax.axvline(0,color='#78899c',lw=1,ls='--')
    for i,(_,v) in enumerate(df.iterrows()):
        z=v[f];col=('#007e76' if z>0 else '#bb4924' if z<0 else '#738396')if not j else '#2362b7'
        ax.hlines(i,v['lo_'+s],v['hi_'+s],color=col,alpha=.6,lw=2.3)
        ax.scatter(z,i,c=col,s=48 if i==9 else 31,marker='D' if i==9 else 'o',zorder=3)
        ax.text(.99,i,format(z,'+.2f') if z!=0 else '0.00',transform=ax.get_yaxis_transform(),ha='right',va='center',color=col,weight='bold')
fig.text(.035,.044,'点为配对差，横线为按榜分层、逐题配对重采样的 95% 区间。各榜正确率差的区间均包含零。',color='#52647a')
save(fig,'benchmarks')
