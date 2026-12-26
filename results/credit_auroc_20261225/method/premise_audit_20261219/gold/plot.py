from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.metrics import roc_curve,roc_auc_score
D=Path(__file__).resolve().parent
p=pd.read_csv(D/'histories.csv')
F=lambda n:FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=n)
navy='#183b50';green='#00776b';red='#c95728';slate='#637994';grey='#9cacba'
fig,ax=plt.subplots(1,2,figsize=(12,5.5))
fig.subplots_adjust(left=.075,right=.976,top=.765,bottom=.2,wspace=.24)
fig.text(.052,.906,'改写历史文字后，Gold 的变化能识别哪些重答改善？',fontproperties=F(17),color=navy)
fig.text(.053,.836,'32 道共同错题，3 个检查点。每条历史固定图片和裁图请求，只把既往 Caption 正文替换为中性句。',fontproperties=F(10),color='#415769')
for a in ax:
 a.spines[['top','right']].set_visible(False)
 a.spines[['left','bottom']].set_color(grey)
 a.tick_params(colors='#496077',labelsize=9,length=0,pad=5)
 a.grid(color='#e6ecf0',linewidth=.6);a.set_axisbelow(True)
a,b=ax
a.set_title('同一条历史的变化',fontproperties=F(12),loc='left',color=navy)
a.axhline(0,color=grey,lw=1)
a.axvline(0,color=grey,lw=1)
# Separate overlapping points vertically without changing their horizontal positions.
for y,v in p.groupby('Y_caption'):
 slots=[];offs=[]
 for i in v.sort_values('D_caption').itertuples():
  cand=[0]+[k*c for k in range(1,60) for c in (1,-1)]
  j=next(k for k in cand if all(abs(i.D_caption-last)>.035 or k!=layer for last,layer in slots))
  slots.append((i.D_caption,j));offs.append(j)
 for x,j in slots:
  a.scatter(x*100,y*4+j*min(.159,.365/max(1,max(map(abs,offs)))),s=28,alpha=.83,color=red if y<0 else green if y>0 else grey,lw=.3,edgecolors='white',zorder=3)
a.set(xlim=(-104,104),ylim=(-4.6,4.6),yticks=range(-4,5))
a.set_xlabel('中性减原文的 Gold（百分点）',fontproperties=F(10))
a.set_ylabel('四次重答中答对次数的变化',fontproperties=F(10))
b.set_title('识别重答正确次数增加的历史',fontproperties=F(12),loc='left',color=navy)
b.plot([0,1],[0,1],c=grey,ls='--',lw=1)
for s,title,c in [(p.D_caption,'Gold 差',green),(p.G_neutral,'中性 Gold',red),(p.G_raw,'原文 Gold',slate)]:
 y=p.Y_caption>0;f,t,_=roc_curve(y,s)
 b.plot(f,t,color=c,lw=2,label=f'{title}    {roc_auc_score(y,s):.3f}')
b.set(xlim=(-.01,1.01),ylim=(-.01,1.01))
b.set_xlabel('假阳性率',fontproperties=F(10));b.set_ylabel('真阳性率',fontproperties=F(10))
b.legend(loc='lower right',prop=F(9.5),framealpha=.94,edgecolor='none',title='AUROC',title_fontsize=9)
fig.text(.053,.043,'左图每点为一条历史，纵向轻微错开以显示重叠。右图正类为 20 条改善历史，负类含 71 条持平和 5 条退步。',fontproperties=F(9.5),color='#506576')
fig.savefig(D/'gold.png',dpi=190);fig.savefig(D/'preview.png',dpi=80)
