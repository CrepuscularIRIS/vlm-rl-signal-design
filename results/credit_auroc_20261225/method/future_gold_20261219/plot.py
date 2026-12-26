from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
D=Path(__file__).resolve().parent
ch='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
assert Path(ch).is_file()
F=lambda size:FontProperties(fname=ch,size=size)
p=pd.read_csv(D/'predictions.csv');t=p[p.set=='G2_17']
v=pd.read_csv(D/'oof.csv');v=v[v.kind=='G2']
fig,axes=plt.subplots(1,3,figsize=(13,4.85))
fig.subplots_adjust(left=.058,right=.987,wspace=.22,bottom=.19,top=.78)
fig.text(.048,.925,'Future Gold 探针   /   选择题，首裁之后',fontproperties=F(17),color='#142e46')
allrows=[]
for j,(ax,df,y,title) in enumerate(zip(axes,[t,v,t],[t.t>=.70,v.GT>=.70,t.Y],['第 17 步   ·   末态 Gold ≥ 0.70','第 15–16 步五折   ·   末态 Gold ≥ 0.70','第 17 步   ·   实际交卷正确'])):
 ax.set_aspect('equal');ax.set(xlim=(-.01,1.01),ylim=(-.01,1.01))
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['left','bottom']].set_color('#9aaab4')
 ax.tick_params(colors='#496077',labelsize=9,length=0,pad=5)
 ax.grid(color='#e6ecf0',linewidth=.6)
 ax.set_title(title,fontproperties=F(11.7),loc='left',pad=12,color='#142e46')
 ax.plot([0,1],[0,1],c='#a8b3bb',ls='--',lw=1)
 for k,c,name in [('G','#d16820','当前 Gold'),('GH','#006978','Gold + 隐藏态')]:
  f,r,thr=roc_curve(y,df[k],drop_intermediate=False)
  ax.plot(f,r,color=c,lw=2,label=f'{name}   {roc_auc_score(y,df[k]):.3f}')
  allrows.extend(dict(panel=j,model=k,threshold=z,fpr=x,tpr=h) for x,h,z in zip(f,r,thr))
 ax.legend(loc='lower right',prop=F(9),frameon=True,facecolor='white',edgecolor='none',framealpha=.95)
 ax.set_xlabel('假阳性率',fontproperties=F(10))
 if j==0:ax.set_ylabel('真阳性率',fontproperties=F(10))
fig.text(.048,.02,'第 17 步留出 128 条、43 个图族。五折样本外预测 889 条、318 个图族。两者仅包含继续取图并正常交卷的路径。',fontproperties=F(9.5),color='#496077')
fig.savefig(D/'roc.png',dpi=185)
fig.savefig(D/'preview.png',dpi=78)
pd.DataFrame(allrows).to_csv(D/'roc_points.csv',index=False)
