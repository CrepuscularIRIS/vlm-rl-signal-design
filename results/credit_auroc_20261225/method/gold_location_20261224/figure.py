import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
ink='#162d41'
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP'],'text.color':ink,'axes.labelcolor':ink,'font.size':11,'axes.unicode_minus':False})
fig=plt.figure(figsize=(12.8,5.9),dpi=120,facecolor='#ffffff')
fig.text(.035,.92,'成功轨迹上，乘积分数换了 21 个位置，净少 1 个错配',weight='bold',fontsize=19)
fig.text(.035,.854,'B16 选择题   /   37 个原图家族   /   114 条自然轨迹   /   200 个位置   /   每侧 4 次提案，独立读者四答',color='#496579')
fig.text(.035,.75,'每条轨迹选一处   ·   数字为条数',fontsize=13,weight='bold')
fig.text(.541,.75,'窗口 AUROC   ·   高分预测列中的事件',fontsize=13,weight='bold')
a=fig.add_axes([.131,.183,.295,.49])
m=pd.read_csv('moves.csv').query("label=='L' and baseline=='gate'")
colors=['#b74934','#d9e3ea','#14786c']
for yy,y in enumerate([1,0]):
 for j,rule in enumerate(['gate','pos','s']):
    r=m[(m.y==y)&(m.rule==rule)].iloc[0]
    v=4*yy+j;left=0
    for k,c in enumerate([r.mis,r.ties,r.correct]):
        a.barh(v,c/r.n,left=left,color=colors[k],height=.78)
        a.text(left+.5*c/r.n,v,str(c),fontsize=10.5,ha='center',va='center',color=ink if k==1 else 'white')
        left+=c/r.n
    a.text(-.035,v,['最早前平后升','最大涨幅','最大乘积 S'][j],ha='right',va='center')
 a.text(-.31,yy*4-.88,['成功   L < 0 为错配','失败   L > 0 为错配'][yy],va='center',weight='bold',fontsize=10)
a.set(xlim=(0,1),ylim=(6.5,-1.3));a.axis('off')
a.legend(handles=[Patch(fc=c,label=l) for c,l in zip(colors,['错配','平局','与终局同号'])],ncol=3,loc='upper left',bbox_to_anchor=(-.34,-.01),frameon=False,handlelength=1)
b=fig.add_axes([.571,.183,.397,.408])
d=pd.read_csv('auroc.csv').query('match=="all"')
mm=['gate_pick','pos','u','s','loss','recover','odds','b']
mat=[]
for scope in ['success','failure']:
 for e in ['change','mis','direction']:
    q=d[(d.scope==(scope+'_direction' if e=='direction' else scope))&(d.target==('mis' if e=='direction' else e))]
    mat.append(q.set_index('score').loc[mm].auc.values)
cmap=LinearSegmentedColormap.from_list('u',['#c4a174','#f5f6f7','#5b97c3'])
b.imshow(np.array(mat).T,aspect='auto',vmin=.23,vmax=.77,cmap=cmap)
for i,row in enumerate(mat):
 for j,v in enumerate(row):b.text(i,j,f'{v:.3f}'[1:],ha='center',va='center',fontsize=10,weight='bold' if j==3 else 'normal')
for i,label in enumerate(['旧规则选中','正涨幅','不确定性 U','乘积 S','前刀跌幅','跌后回升量','对数赔率差','后刀 Gold']):
 b.text(-.63,i,label,ha='right',va='center',fontsize=10,weight='bold' if i==3 else 'normal')
for i,label in enumerate(['非零','错配','去平错配']*2):b.text(i,-1.09,label,ha='center',fontsize=9)
for i,label in enumerate(['成功轨迹','失败轨迹']):b.text(i*3+1,-2, label,weight='bold',ha='center',fontsize=10)
b.axvline(2.5,color='white',lw=3)
b.axis('off')
fig.text(.035,.037,'平局表示四次提案的平均重答分相同。去平错配只比较正负方向。窗口按抽样概率加权，选位统计覆盖全部 114 条轨迹。',fontsize=10,color='#496579')
fig.savefig('overview.png')
