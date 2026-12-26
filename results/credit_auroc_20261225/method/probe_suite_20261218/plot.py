import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from pathlib import Path
root=Path(__file__).resolve().parent
def read(k):return json.loads((root/(k+'.json')).read_text())
r=read('metrics')['results'];b=read('budget');c=read('controls')
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlepad':13,'axes.unicode_minus':False,'text.color':'#152945','axes.labelcolor':'#40526a','xtick.color':'#40526a','ytick.color':'#40526a'})
fig,ax=plt.subplots(1,3,figsize=(14,5.25),gridspec_kw={'width_ratios':[1.17,1,1.08]})
fig.subplots_adjust(left=.088,right=.98,top=.72,bottom=.25,wspace=.4)
fig.text(.03,.90,'首裁后能预测什么？',weight='bold',fontsize=20)
fig.text(.03,.822,'固定预算 5 刀   /   复用同一批 152 个历史   /   误差线为图像家族 bootstrap 95% 区间   /   探索性离线回放',color='#546981',fontsize=11)
palette=['#3159a7','#de842e','#008578']
labels=['SFT','A16','B16']
keys=['SFT','A','B']
for a in ax:
    a.set_axisbelow(True);a.tick_params(length=0,pad=6)
a=ax[0];a.set_title('01    跨历史判别力',loc='left')
a.grid(axis='x',color='#dfE6ef')
for j,t in enumerate(keys):
 for i,(task,model) in enumerate([('evidence','rawG'),('future','GL'),('efficient2','GL'),('long_failure','GLR'),('recovery','G')]):
    p,l,h=r[t][task]['metrics'][model]['auc']
    a.errorbar(p,4-i+.19*(1-j),xerr=[[p-l],[h-p]],fmt='o',color=palette[j],ms=4,lw=1.35,label=labels[j] if i==0 else None)
a.set(yticks=range(5),yticklabels=['恢复事件','长搜失败','两刀内成功','最终成功','直接作答'],xlim=(.48,.98),xlabel='AUROC')
a.axvline(.5,color='#8091a7',ls=':',lw=1.2)
a.legend(loc='lower right',frameon=False,fontsize=9,borderaxespad=.05)
a=ax[1];a.set_title('02    同题异果，固定五刀轨迹',loc='left');a.grid(axis='y',color='#dfe6ef')
for j,k in enumerate(['H','Gold16']):
    p,l,h=np.array(c[k]['depth']).T
    a.errorbar(np.arange(1,5)+.06*(j-.5),p,yerr=[p-l,h-p],fmt='o-',capsize=3,ms=5,color=palette[j],label=['H51','Gold16'][j])
a.set(xticks=[1,2,3,4],ylim=(.46,.72),xlabel='已交付裁图数',ylabel='当前 Gold 的配对正确率')
a.axhline(.5,color='#8091a7',ls=':');a.legend(frameon=False,loc='upper left',fontsize=9)
a=ax[2];a.set_title('03    许可差大于零时允许探索',loc='left')
a.grid(axis='x',color='#dfe6ef')
for j,t in enumerate(keys):
    p,l,h=np.array(b[t]['positive']['vs_match_crops'])*100
    a.errorbar(p,2-j,xerr=[[p-l],[h-p]],fmt='o',color=palette[j],capsize=4,ms=6)
    a.text(p,2-j+.18,f'+{p:.2f}',ha='center',weight='bold',color=palette[j])
a.axvline(0,color='#8091a7',ls=':')
a.set(yticks=[2,1,0],yticklabels=labels,xlim=(-.12,2.95),ylim=(-.45,2.56),xlabel='较同来源等平均裁数随机分配的差值（百分点）')
fig.text(.03,.058,'左图各目标的有效样本不同。中图使用旧模板及混合组。右图依赖标准答案，不能直接部署。三个模型共用题目，非独立重复。',fontsize=10,color='#546981')
for ext in ('png','svg'):fig.savefig(root/('overview.'+ext),dpi=160)
