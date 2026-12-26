from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
d=Path(__file__).resolve().parent
a=pd.read_csv(d/'auc.csv').set_index(['sample','target','method','score']).sort_index()
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
dark='#172e43'
fig,axes=plt.subplots(1,3,figsize=(13,4.95))
fig.subplots_adjust(left=.152,right=.983,wspace=.13,top=.70,bottom=.20)
def label(x,y,t,sz,c=dark,**kw):
    fig.text(x,y,t,fontproperties=font,fontsize=sz,color=c,**kw)
label(.025,.9,'同一轮的 Gold 变化，能预测哪种改善？',18)
label(.025,.824,'B16 历史动作   /   点为 AUROC，横线为按图族重抽的 95% 区间，虚线为随机排序 0.50',11,'#49667d')
for i,(ax,key,title) in enumerate(zip(axes,[('MC_headroom','rise','matched_before'),('MC_zero','rise','pooled'),('shared','y','same_prefix')],['同裁前答对次数 · 当刀改善','裁前四答全错 · 至少答对一次','同首刀历史 · 自然终局正确'])):
    ax.set_title(title,fontproperties=font,fontsize=12,color=dark,pad=10)
    ax.set_xlim(.22,1.06)
    ax.set_ylim(-.56,5.56)
    ax.set_xticks([.3,.5,.7,.9])
    ax.set_yticks([])
    ax.tick_params(axis='x',colors='#49667d',length=0,labelsize=10)
    ax.axvline(.5,color='#8094a3',linestyle='--',lw=1,zorder=1)
    for s in ax.spines.values(): s.set_visible(False)
    for j,(field,name,color) in enumerate(zip(['round','text','resid','detail','visual','higher'],['整轮 Gold','文字插入增量','扣除文字后残差','真实图减旧像素','真实图减灰图','高密度区域占比'],['#087965','#62768b','#3558ae','#b2591c','#b2591c','#62768b'])):
        row=a.loc[key+(field,)]
        y=5-j
        if j%2==0:ax.axhspan(y-.48,y+.48,color='#f0f5f9',zorder=0)
        if i==0:ax.text(.2,y,name,ha='right',va='center',fontproperties=font,fontsize=11,color=dark)
        ax.plot([row.lo,row.hi],[y,y],color=color,lw=2)
        ax.plot(row.auc,y,'o',color=color,ms=7)
        ax.text(1.045,y,f'{row.auc:.3f}',color=color,fontsize=10,ha='right',va='center')
label(.025,.055,'左、中图用选择题正确选项概率，样本有重叠。右图用旧版答案串平均 logp，共 18 组。文字插入是代理测量。',10,'#49667d')
fig.savefig(d/'auc.png',dpi=145)
