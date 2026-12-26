import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd, numpy as np
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#15374E','axes.labelcolor':'#405770','xtick.color':'#405770','ytick.color':'#405770','pdf.fonttype':3})
f,axes=plt.subplots(1,3,figsize=(14.6,5.8))
f.subplots_adjust(left=.15,right=.977,bottom=.22,top=.73,wspace=.33)
f.text(.043,.90,'后刀拿到证据，能否据此给前刀分配信用？',fontsize=20,weight='bold')
f.text(.043,.823,'横轴为 AUROC，横线为 95% 图族配对重抽区间。不同列的样本与判定目标不同。',color='#516780')
names=['gate','positive','surplus','soft','odds','oddspos']
labels=['前平后升门控','后刀概率正增量','超过前两次的增量','扣前刀波动','后刀对数赔率差¹','仅保留正赔率差¹']
for j,(ax,title) in enumerate(zip(axes,['深轮 · 两刀净改善','首窗 · 后刀重答改善','首窗 · 留出动作引导为正'])):
    ax.set_title(title,loc='left',fontsize=13,pad=16,fontweight='bold')
    ax.axvline(.5,ls='--',c='#62748A',lw=1)
    ax.set_yticks(np.arange(len(names)),labels if j==0 else ['']*len(names))
    ax.tick_params(length=0,pad=7)
    ax.set_ylim(len(names)-.4,-.65)
    ax.set_xlim(.28,.90)
    ax.set_xticks([.3,.4,.5,.6,.7,.8,.9])
    ax.grid(axis='y',lw=.7,color='#e1e8ef')
    for tag,col,off in ([('deep','#273951',0)] if j==0 else [('b51','#017963',-.13),('a51','#B85A25',.13)]):
        v=pd.read_csv(tag+'_auc.csv')
        p,t=[('success_mc','end'),('action','rise'),('half','guide')][j]
        s=v[(v.panel==p)&(v.target==t)&(v.match=='all')].set_index('signal')
        for k,m in enumerate(names):
            a=s.loc[m if j==0 else 'raw_'+m];y=k+off
            ax.plot([a.lo,a.hi],[y,y],color=col,lw=1.7);ax.plot(a.auc,y,'o',color=col,ms=5)
            ax.text(a.hi+.012,y,f'{a.auc:.3f}',ha='left',va='center',color=col,fontsize=8)
for x,col,t in [(.06,'#273951','B16 成功选择题，320 窗'),(.34,'#017963','B51，1,002 次实际二裁'),(.58,'#B85A25','A51，1,108 次实际二裁')]:
    f.text(x,.099,'●  '+t,color=col,fontsize=10)
f.text(.06,.033,'¹ 短答使用正文平均对数概率差。右列在同一首窗的另一半动作上判断引导，304 个方向共 152 个图族。',fontsize=10,color='#516780')
for ext in ('png','pdf'):f.savefig('auc.'+ext,dpi=160)
