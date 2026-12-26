import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False})
fig,(a,b)=plt.subplots(1,2,figsize=(12,4.75))
fig.subplots_adjust(left=.13,right=.968,wspace=.35,bottom=.25,top=.69)
ink='#132F45';teal='#04776B';blue='#3762BC';orange='#BB501F'
fig.text(.026,.896,'Signed Gold 翻号后，固定轨迹的生成概率怎样变？',weight='bold',fontsize=18,color=ink)
fig.text(.026,.821,'Qwen3-VL-4B   /   SG8 → SG16     ·     同一位置回放，按原图等权，横线为 95% 重采样区间',color='#446078',fontsize=11)
def point(ax,y,v,lo,hi,c,label=None):
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',color=c,ecolor=c,capsize=3,elinewidth=1.8,ms=6,label=label)
for ax in (a,b):
    ax.axvline(0,color='#8CA0B4',lw=1.2)
    ax.tick_params(length=0,pad=7,labelcolor=ink)
    ax.grid(axis='x',color='#E2EAF0',linewidth=.7);ax.set_axisbelow(True)
a.set_title('混合组  ·  每个 token 的平均 Δlogp',loc='left',fontsize=12,color=ink,weight='bold')
data=pd.read_csv('by_group.csv').query('category=="mixed"')
ys=[]
for i,tag in enumerate(['neg','up','pos','down']):
    for fld,k,c in [('caption',.13,teal),('box',-.13,blue)]:
        r=data[(data.tag==tag)&(data.field==fld)].iloc[0]
        point(a,3-i+k,r.u,r.u_lo,r.u_hi,c,('Caption' if fld=='caption' else 'BBox') if i==0 else None)
    ys.append(['负 → 负','负 → 正','正 → 正','正 → 负'][i]+f'   {r.n_items} 刀')
a.set_yticks([3,2,1,0],ys);a.set_ylim(-.5,3.55);a.set_xlim(-.05,.05)
a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False)
b.set_title('同一历史  ·  继续倾向变化（百分点）',loc='left',fontsize=12,color=ink,weight='bold')
for j,s in enumerate(['train','holdout']):
    for i,r in pd.read_csv('continue.csv').query("split==@s and depth<5").iterrows():
        point(b,4-r.depth+(.13 if j==0 else -.13),r.dc*100,r.dc_lo*100,r.dc_hi*100,[ink,orange][j],['训练轨迹','第 17 步未更新轨迹'][j] if r.depth==0 else None)
b.set_yticks(range(5),['第四刀后','第三刀后','第二刀后','第一刀后','原图']);b.set_ylim(-.52,4.55);b.set_xlim(-1.4,6.8)
b.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False,fontsize=10)
fig.text(.026,.032,'固定前缀只衡量累计变化。后续深度仅统计到达该位置的轨迹，继续倾向按三种裁图行为首 token 的概率求和。',fontsize=9,color='#526C80')
fig.savefig('summary.png',dpi=145)
