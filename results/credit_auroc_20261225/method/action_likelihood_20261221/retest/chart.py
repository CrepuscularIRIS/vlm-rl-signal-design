from dataset import P
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
def cn(sz,b=False):
 return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size=sz)
d=pd.read_csv(P/'all_auc.csv')
spec=[('B','touch','B51 触及','157 / 383'),('B','cov90','B51 覆盖九成','61 / 383'),('S','cov90','SFT 覆盖九成','47 / 206'),('mc','rise','选择题重答改善','260 / 787'),('short','rise','短答重答改善','37 / 161')]
rows=[('dp','概率差'),('dlog','对数概率差'),('trace','TRACE 单步'),('odds','对数赔率差'),('margin','概率 Margin 差'),('logmargin','对数 Margin 差'),('negH','负熵变化'),('top','正确项首位变化'),('tv','分布总变差'),('js','JS 散度'),('box_sum','坐标对数似然总和'),('box','请求 D · BBox'),('cap','请求 D · Caption'),('full','请求 D · 完整请求')]
navy='#132d46';muted='#52687c'
fig,ax=plt.subplots(figsize=(11.4,7.15),dpi=155)
ax.set_xlim(-1.63,5.05);ax.set_ylim(-1.86,len(rows)+3.35);ax.axis('off')
ax.text(-1.55,16.45,'Gold 读分的区分能力随评价目标变化',color=navy,fontproperties=cn(16,True))
ax.text(-1.55,15.7,'AUROC  ·  每列固定同一批样本，列标题下为正例数 / 总数。0.5 对应随机排序。',color=muted,fontproperties=cn(10))
raw=[]
for i,(tag,lab,title,counts) in enumerate(spec):
 sub=d[(d.tag==tag)&(d.label==lab)&(d.scope=='all')].set_index('signal')
 ax.text(i+.5,14.85,title,color=navy,fontproperties=cn(10,True),ha='center')
 ax.text(i+.5,14.25,counts,color=muted,ha='center',fontsize=9)
 for j,(sig,name) in enumerate(rows):
  y=len(rows)-j-1
  if i==0:ax.text(-1.55,y+.47,name,color=navy,fontproperties=cn(10,j==0),va='center')
  val=sub.loc[sig].auc if sig in sub.index else None
  text='—' if val is None else f'{val:.3f}'
  if val is not None:raw.append([tag,lab,sig,name,*sub.loc[sig,['auc','lo','hi','diff','dlo','dhi']]])
  col='#f3f6fa' if val is None else plt.cm.BrBG(.5+np.clip((val-.5)*1.75,-.4,.4))
  ax.add_patch(plt.Rectangle((i+.01,y+.02),.98,.93,fc=col,ec='none'))
  ink=muted if val is None else ('white' if val>.652 or val<.337 else navy)
  ax.text(i+.5,y+.47,text,va='center',ha='center',color=ink,fontsize=10,weight='bold' if j==0 else 'normal')
ax.text(-1.55,-.68,'SFT 读取 B16 的请求。重答改善指禁裁四次作答的正确次数增加。破折号表示无对应读分或未定义。',color=muted,fontproperties=cn(9))
ax.text(-1.55,-1.38,'Gold 差分已使用新回图。请求 D 固定实际生成的请求，仅弱化前一张回图。色深表示偏离 0.5 的幅度。',color=muted,fontproperties=cn(9))
fig.subplots_adjust(left=.02,right=.99,top=.99,bottom=.02)
fig.savefig(P/'overview.png',facecolor='white')
pd.DataFrame(raw,columns=['panel','label','signal','name','auc','lo','hi','difference','diff_lo','diff_hi']).to_csv(P/'overview.csv',index=False)
