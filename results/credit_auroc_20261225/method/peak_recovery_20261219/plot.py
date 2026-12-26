import pandas as pd
import numpy as np
from matplotlib import pyplot as plt,font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False})
d=pd.read_csv('bench.csv').query('scope=="all"')
z=pd.read_csv('families.csv')
z=z.sort_values(['C','MC','CM'],ascending=False)
fig,(a,b)=plt.subplots(1,2,figsize=(13,6.7),gridspec_kw={'width_ratios':[1.06,1]})
fig.subplots_adjust(top=.77,bottom=.19,left=.07,right=.97,wspace=.24)
fig.text(.045,.925,'首窗看错区域后，4B 能否用好后来补进的证据？',size=20,weight='bold',color='#17324e')
fig.text(.045,.865,'同一批 12 道 O3 派生题  /  每个条件独立记分，每题 8 次  /  左图沿用历史自然续写，右图为本地冻结 SFT 禁裁重答',color='#526879')
for i,(model,color,lab) in enumerate([('SFT','#61788e','4B SFT'),('GRPO','#ae4c20','4B GRPO'),('GLM-5.4','#07857a','GLM 5.4'),('DeepSeek-v4.1-flash','#284b9d','DS v4.1 Flash')]):
 y=100*d[d.model==model].set_index('state').loc[list('CBTM')].pass1.to_numpy()
 xs=np.arange(4)+(i-1.5)*.21
 a.bar(xs,y,width=.184,color=color,label=lab)
 for x,h in zip(xs,y):a.text(x,h+1,f'{h:.0f}',ha='center',fontsize=9,color=color)
a.set_title('A    自然终答正确率（%）',loc='left',fontweight='bold',pad=10)
a.legend(ncol=2,loc='upper right',fontsize=9,frameon=False)
a.set_xticks(range(4),['清晰 C','模糊 B','截断 T','错区 M'])
a.set_ylim(0,102);a.set_axisbelow(True);a.grid(axis='y',color='#dbe3e9')
a.spines[:].set_visible(False);a.tick_params(length=0)
cols=['M','MB','MC','CM','C'];b.imshow(z[cols],cmap='GnBu',vmin=0,vmax=9,aspect='auto')
for j,v in enumerate(z[cols].values):
 for k,h in enumerate(v):b.text(k,j,str(h),ha='center',va='center',color='white' if h>5 else '#18324a')
b.set_xticks(range(5),['错区','错→模糊','错→清晰','清晰→错','清晰'])
b.set_yticks(range(len(z)),[x.split(':')[1] for x in z.uid])
b.set_title('B    逐题答对次数（每格满分 8）',loc='left',fontweight='bold',pad=10)
b.tick_params(length=0,pad=6);b.spines[:].set_visible(False)
for i,v in enumerate(z[cols].sum()):b.text(i,12.72,f'{v}/96',ha='center',va='center',fontsize=10,clip_on=False,color='#153851',weight='bold')
fig.text(.046,.055,'C 与 B 使用同一目标框。API 与 4B 的动作协议不同。右图由实验指定观察顺序，不能解释为模型自主定位成功率。',color='#526879',size=10)
fig.savefig('comparison.png',dpi=155)
