import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import json
from pathlib import Path
import numpy as np
from matplotlib import font_manager
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'text.color':'#183547','axes.labelcolor':'#183547','xtick.color':'#375365','ytick.color':'#375365'})
data=json.loads(Path('receipts/stats.json').read_text())['all']
fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.85),gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(left=.17,right=.97,top=.74,bottom=.22,wspace=.20)
fig.text(.025,.92,'首刀信用在独立后缀中能否复现？',fontsize=17,weight='bold')
fig.text(.025,.852,'SG8 冻结  /  105 个图族  /  每个条件独立重采样 3 次  /  单次排序，另外两次验收',fontsize=10,color='#516a78')
left.set_title('选中条件的正确率增量与 95% 区间',loc='left',size=11,pad=10)
right.set_title('单次有方向后，另两次的结果',loc='left',size=11,pad=10)
keys=['BH','PH','BP','one']
left.axvline(0,color='#7a8f9a',lw=1,ls='--')
colors=['#087e7c','#d86b43','#cfdae0']
for i,k in enumerate(keys):
    v=data[k]
    val,lo,hi=v['lift']
    left.plot([lo,hi],[i,i],lw=2.4,c='#346683')
    left.scatter(val,i,c='#143853',s=42,zorder=3)
    left.text(val,i-.20,f'{val:+.2f}  [{lo:.2f}, {hi:.2f}]',ha='center',size=9)
    x=0
    for m,c in zip(['same','opposite','ref_tie'],colors):
        cnt=v[m];right.barh(i,cnt,left=x,height=.48,color=c)
        if cnt:right.text(x+cnt/2,i,str(cnt),ha='center',va='center',color='#142e42' if m=='ref_tie' else 'white',fontsize=9)
        x+=cnt
    right.text(x+2,i,str(x),ha='left',va='center',fontsize=9)
left.set_yticks(range(4),['完整请求  B − H','计划  P − H','坐标  B − P','仅补一条  Y0 − H'])
right.set_yticks([])
for ax in (left,right):
    ax.set_ylim(3.5,-.65)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#d0d9dc')
    ax.tick_params(axis='both',length=0,pad=6,labelsize=9.5)
    ax.grid(axis='x',color='#e7edef',lw=.8);ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(5))
left.set_xlabel('相对均匀选择的百分点',size=10)
left.margins(x=.30)
right.set_xlim(0,1.15*max(data[k]['active'] for k in keys))
right.legend(['同向','反向','持平'],frameon=False,ncol=3,fontsize=9,loc='upper left',bbox_to_anchor=(0,-.09))
fig.text(.025,.037,'每题轮换 3 次，区间按图族重抽。右图仅计单次有方向的轮换。最后一行复用原成功或失败标签，属于补充检查。',size=9,color='#566f7e')
fig.savefig('results.png',dpi=170)
