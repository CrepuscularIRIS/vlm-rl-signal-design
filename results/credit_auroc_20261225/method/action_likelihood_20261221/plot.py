import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import pandas as pd
def cjk(sz,b=False):
 return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size=sz)
navy='#162e48';teal='#007b73';slate='#657687';orange='#bb4c19'
fig,axes=plt.subplots(1,2,figsize=(11,4.65),dpi=170)
fig.subplots_adjust(left=.16,right=.97,top=.735,bottom=.22,wspace=.24)
fig.text(.035,.89,'上一刀裁偏后，哪种读分能区分下一刀是否触及目标？',fontproperties=cjk(16,True),color=navy)
fig.text(.035,.817,'点为 AUROC，横线为按原图重抽的 95% 区间。虚线 0.5 表示随机排序。',fontproperties=cjk(10),color=slate)
for ax,tag,title in zip(axes,['B','S'],['B51 自身读分  ·  383 刀，153 个图族','SFT 读 B16 轨迹  ·  206 刀，29 个图族']):
 v=pd.read_csv(tag+'_auc.csv').query("group=='all' and label=='touch'").set_index('score')
 ax.set_title(title,loc='left',fontproperties=cjk(11,True),color=navy,pad=9)
 ax.set_xlim(.25,.83);ax.set_ylim(-.55,4.55)
 ax.set_xticks([.3,.4,.5,.6,.7])
 ax.axvline(.5,color=slate,linestyle='--',lw=1.3)
 ax.set_yticks([])
 ax.tick_params(axis='x',labelsize=9,colors=slate,length=0,pad=6)
 ax.spines[:].set_visible(False)
 for j,(k,label) in enumerate(zip(['cap','box','full','pre','delta' if tag=='B' else 'raw'],['D   Caption','D   BBox','D   完整请求','当前 Gold','新回图后 ΔGold'])):
  y=4-j
  if tag=='B':ax.text(.241,y,label,ha='right',va='center',fontproperties=cjk(10),color=navy)
  row=v.loc[k];x=row.auc
  color=teal if j<3 else (slate if j==3 else orange)
  ax.axhline(y,color='#e5ebf0',lw=.8,zorder=0)
  ax.plot([row.lo,row.hi],[y,y],color=color,lw=2,solid_capstyle='round')
  ax.scatter(x,y,color=color,s=48,edgecolor='white',zorder=3)
  ax.text(.82,y,f'{x:.3f}',va='center',ha='right',color=color,weight='bold',size=10)
fig.text(.035,.05,'D 只用请求前的回图和实际请求。事后 ΔGold 还看到了新回图。命中指与任一参考框有正面积交集。',fontproperties=cjk(9),color=slate)
fig.savefig('auc.png',facecolor='white')
