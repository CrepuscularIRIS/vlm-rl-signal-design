"""Draw all report figures. Matplotlib, NumPy and Noto Sans CJK required."""
import sys,csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
here=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else here/'recomputed'
out.mkdir(exist_ok=True,parents=True)
def read(name):
    with (here/'data'/name).open() as f:return list(csv.DictReader(f))
train=read('training.csv')
summary={(r['model'],r['split']):r for r in read('summary.csv')}
ink='#152D45'; muted='#48627A'; grid='#DFE7EE'
col={'B0':'#435977','FW':'#C45619','SG':'#007F77'}
mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK JP'],'font.size':11,'axes.titlesize':13,
    'axes.titleweight':'bold','axes.titlecolor':ink,'text.color':ink,'xtick.color':muted,'ytick.color':muted,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':grid,
    'pdf.fonttype':3,'axes.unicode_minus':False,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def header(fig,head,subtitle):
    fig.text(.05,.951,head,weight='bold',size=19,va='top')
    fig.text(.05,.951-.395/fig.get_figheight(),subtitle,size=11,color=muted,va='top')
def save(fig,name):
    for typ in ('png','pdf'):
        fig.savefig(out/(name+'.'+typ),dpi=170,facecolor='white',metadata={'Creator':'Signed Gold / Caption v5.1'})
    plt.close(fig)
def curves(name,title,sub,spec,ncols=3):
    nrows=len(spec)//ncols
    fig,axes=plt.subplots(nrows,ncols,figsize=(14.8,3.0*nrows+1.88))
    hh=fig.get_figheight()
    fig.subplots_adjust(left=.064,right=.975,bottom=.78/hh,top=1-1.63/hh,wspace=.28,hspace=.61)
    header(fig,title,sub)
    arts=[]
    for j,ax in enumerate(axes.flat):
        label,metric,scale=spec[j]
        ax.set_title(label,loc='left',pad=8)
        ax.grid(axis='y',color=grid,linewidth=.8)
        ax.set_xlim(.65,16.35);ax.set_xticks([1,4,8,10,12,16])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.axvline(8.5,ls=':',color='#93A8BA',lw=1.1)
        if metric.startswith('diff'):ax.axhline(0,color=col['B0'],lw=1,ls='--')
        for arm,marker in zip(['B0','FW','SG'],['s','^','o']):
            if metric.startswith('diff') and arm=='B0':continue
            rows=[t for t in train if t['arm']==arm]
            x=np.array([int(r['step']) for r in rows])
            y=np.array([float(r[metric]) for r in rows])*scale
            line,=ax.plot(x,y,marker=marker,ms=4.8,linewidth=2,color=col[arm],markeredgewidth=.55,markeredgecolor='white',label=arm)
            if j==0:arts.append(line)
        ax.tick_params(pad=5,labelsize=10)
        ax.margins(y=.13)
    if len(arts)<3:arts=[Line2D([],[],ls='--',color=col['B0'])]+arts
    fig.legend(arts,['B0  基线','FW  保号','SG  有符号'],loc='upper right',bbox_to_anchor=(.985,.955),frameon=False,ncol=3,fontsize=12,handlelength=2)
    fig.text(.05,.22/hh,'横轴为训练步，点为原始值。竖线标出 FW 和 SG 第 8 步后的恢复位置。FW 在第 10 步后停止，SG 和 B0 展示至第 16 步。',color=muted,size=10)
    save(fig,name)
curves('training','训练时，保号版与有符号版的裁图趋势分开','Caption v5.1   /   每步 256 题 × 8 条轨迹   /   训练上限 5 刀   /   第 1 步学习率为零',[
 ('严格正确率 Reward  (%)','reward',100),('平均裁图  (刀 / 轨迹)','mean_crops',1),('一刀轨迹  (%)','one',100/2048),
 ('采样 token NLL  (nat)','entropy_loss',1),('裁图数分布熵 H(C)  (nat)','entropy_C',1),('用满 5 刀  (%)','five',100/2048),
 ('策略损失 PG loss','pg_loss',1),('梯度范数','grad_norm',1),('单步耗时  (分钟)','step_s',1/60)])
curves('diff','相对 B0 的逐步差值','同一步、同一批问题，实验臂减去 B0。横虚线对应零差值。',[
 ('正确率差  (百分点)','diff_reward_pp',1),('均裁差  (刀 / 轨迹)','diff_crops',1),('采样 NLL 差  (nat)','diff_nll',1)])
fig,axes=plt.subplots(1,6,figsize=(14.8,4.85))
fig.subplots_adjust(left=.135,right=.982,top=.65,bottom=.15,wspace=.18)
header(fig,'同一批 1,000 题，按训练步数配对比较','B11   /   同题单次采样   /   上两行比较第 8 步，下两行比较第 16 步')
order=['FW8','SG8','B16','SG16']
for j,(ax,(label,key,scale,upper,digits)) in enumerate(zip(axes,[('Macro (%)','accuracy',100,65,2),('Micro (%)','accuracy',100,65,2),('平均裁图','crops',1,3.7,3),('一刀 (%)','one',100,42,1),('至少六刀 (%)','sixth',100,17,1),('生成 token / 题','tokens',1,440,1)])):
    ax.set_title(label,pad=11,fontsize=12)
    ax.set_xlim(0,upper);ax.set_ylim(-.6,3.9);ax.set_xticks([]);ax.set_yticks([]);ax.spines['bottom'].set_visible(False)
    ax.axhline(1.65,lw=1,color=grid)
    for y,m,l in zip([3.3,2.3,1,0],order,['FW  ·  8 步','SG  ·  8 步','B0  ·  16 步','SG  ·  16 步']):
        val=float(summary[m,'macro' if j==0 else 'micro'][key])*scale
        color=col['B0' if m=='B16' else m[:2]]
        ax.barh(y,upper,height=.65,color='#EEF3F7')
        ax.barh(y,val,height=.65,color=color)
        ax.text(val-.035*upper,y,f'{val:.{digits}f}',ha='right',va='center',color='white',weight='bold',size=11)
        if j==0:ax.text(-upper*.11,y,l,ha='right',va='center',color=color,weight='bold',size=12)
fig.text(.05,.042,'各列从零起，按列内比较。Macro 为九榜等权，其他列按题计算。生成 token 不含提示和回图。',size=10,color=muted)
save(fig,'evaluation')
