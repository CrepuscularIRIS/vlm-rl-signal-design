"""Build figures from completed formal runs only. Does not load or run a model."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
arms={'A':'A51','B':'B51','I':'Immediate','D':'Delay'}
colors=['#64748b','#008578','#285ac7','#cb502b']
names={'ALL':'九榜合计','hrbench_4k':'HR-4K','hrbench_8k':'HR-8K','mme_lite':'MME-Lite','mmmu_pro':'MMMU-Pro','o3bench':'O3-Bench','treebench':'TreeBench','visualprobe_hard':'VP-Hard','vstar':'V*','worldbench':'WorldBench'}
cols=['uid','bench','family']
base=p.parent/'harness_b11_20261225'
x=pd.read_csv(p.parent/'b5_51_20261224/paired.csv.gz',usecols=cols+[a+k for a in arms for k in ['ok','y','c']]).sort_values('uid').reset_index(drop=True)
v=pd.read_csv(base/'per_uid.csv.gz')
check=pd.read_csv(base/'b5_compare.csv')
assert len(x)==8296 and len(v)==33184 and x.groupby('family').bench.nunique().max()==1
matched=[];raw=[];eff=[];results=[]
for a in arms:
    h=x.merge(v[v.arm==a],on=cols,validate='1:1')
    assert len(h)==8296
    h['ok']=h.end.eq('answer')
    h['delta']=h.y-h[a+'y']
    assert (h[a+'y']<=h[a+'ok']).all() and (h.y<=h.ok).all()
    results.append(h.delta.values)
    for name,g in [('ALL',h),*h.groupby('bench')]:
        z=check[(check.arm==a)&(check.bench==name)].iloc[0]
        assert len(g)==z.n and g.delta.sum()==z.net
        for b,C,O,Y in [(5,a+'c',a+'ok',a+'y'),(11,'c','ok','y')]:
            for k in range(b+1):
                r=g[g[C]>=k]; end=r[C].eq(k); ans=end & r[O].eq(1)
                raw.append(dict(arm=a,bench=name,budget=b,k=k,n=len(g),reached=len(r),reach_pct=len(r)*100/len(g),submit=ans.sum(),submit_pct=100*ans.mean(),correct=(ans&r[Y].eq(1)).sum(),other=end.sum()-ans.sum(),continue_n=(~end).sum()))
        for k in range(6):
            r=g[(g.c>=k)&(g[a+'c']>=k)];u=r[a+'c'].eq(k)&r[a+'ok'].eq(1);w=r.c.eq(k)&r.ok
            matched.append(dict(arm=a,bench=name,k=k,n=len(r),families=r.family.nunique(),b5_n=u.sum(),b11_n=w.sum(),b5=100*u.mean(),b11=100*w.mean(),delta5minus11_pp=100*(u.mean()-w.mean()),b5_only=sum(u&~w),b11_only=sum(w&~u)))
        eff.append(dict(arm=a,bench=name,n=len(g),families=g.family.nunique(),b5=z.macro5,b11=z.macro11,delta11minus5_pp=z.macro11-z.macro5,crops5=g[a+'c'].mean(),crops11=g.c.mean(),win=z.win if 'win' in z else z.gain,loss=z.loss,net=z.net,hard11=g.censored.sum(),hard11_pct=100*g.censored.mean(),cap11=g.cap.sum(),cap11_ok=sum(g.cap&g.ok)))
raw=pd.DataFrame(raw); m=pd.DataFrame(matched); e=pd.DataFrame(eff)
# Synchronized within-benchmark family bootstrap for the full formal protocol contrasts.
N=5000;rng=np.random.default_rng(20261225)
diff=x[cols].copy();diff[list(arms)]=np.stack(results,axis=1);diff['n']=1
sims={}
for name,g in diff.groupby('bench'):
    t=g.groupby('family')[['n',*arms]].sum().values.astype(float)
    z=[]
    for j in range(0,N,100):
        d=rng.multinomial(len(t),np.full(len(t),1/len(t)),size=100)@t
        z.append(100*d[:,1:]/d[:,:1])
    sims[name]=np.concatenate(z)
sims['ALL']=np.mean(list(sims.values()),axis=0)
for name,s in sims.items():
    for j,a in enumerate(arms):
        e.loc[(e.arm==a)&(e.bench==name),['lo','hi']]=np.percentile(s[:,j],[2.5,97.5])
d=sims['ALL'][:,3]-sims['ALL'][:,2]
print('D-I interaction (11 minus 5) CI',np.percentile(d,[2.5,97.5]))
for f,q in [('matched',m),('observed',raw),('formal',e)]:
    q.to_csv(p/(f+'.csv'),index=False,float_format='%.6f')
print(e.query("bench=='ALL'").round(3).to_string(index=False))
print(m.query("bench=='ALL' & k==4").round(3).to_string(index=False))
print(raw.query("bench=='ALL' & budget==11 & k>=9").round(2).to_string(index=False))
navy='#132c44';muted='#50677c';orange='#c74a24';blue='#167795';line='#d9e2e9'
def f(size=11,b=False):
    return FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size=size)
def txt(x,y,s,sz=11,c=navy,b=False):
    fig.text(x,y,s,fontproperties=f(sz,b),color=c,va='center')
def style(ax):
    ax.set_axisbelow(True);ax.tick_params(length=0,colors=muted,labelsize=10,pad=6)
    ax.spines[:].set_visible(False)
def grid(ax):
    style(ax);ax.set_ylim(-3,101);ax.set_yticks(range(0,101,25));ax.yaxis.set_major_formatter(PercentFormatter(100,0));ax.grid(axis='y',c=line,lw=.75)
fig=plt.figure(figsize=(13.6,8.5),facecolor='white')
txt(.048,.94,'只剩一次裁图机会时，四个模型都更常交卷',21,navy,True)
txt(.048,.889,'九榜 8,296 题   /   同一检查点对比两套正式评测协议   /   每题各生成一次',11,muted)
txt(.048,.812,'01    同题比较  ·  走到这一步后，当场交卷的比例',13,navy,True)
txt(.683,.812,'●  B5  最多 5 刀',11,orange,True);txt(.817,.812,'●  B11  最多 11 刀',11,blue,True)
for j,(a,label) in enumerate(arms.items()):
    ax=fig.add_axes([.073+.232*j,.535,.18,.185]);grid(ax)
    g=m[(m.arm==a)&(m.bench=='ALL')&(m.k<5)]
    ax.axvspan(3.72,4.28,color='#fdf0e8');ax.set_xlim(-.1,4.37);ax.set_xticks(range(5))
    if j:ax.set_yticklabels([])
    for tag,col,marker,ls in [('b11',blue,'s','--'),('b5',orange,'o','-')]:
        ax.plot(g.k,g[tag],color=col,marker=marker,ls=ls,lw=2.2,ms=4.6)
        v=g[tag].iloc[-1]
        ax.text(3.93,v+(9 if tag=='b5' else -11),f'{v:.1f}%',ha='right',va='center',color=col,fontsize=10,weight='bold')
    ax.set_title(label,loc='left',fontproperties=f(12,True),color=navy,pad=9)
    ax.set_title(f'+{g.delta5minus11_pp.iloc[-1]:.1f} pp',loc='right',fontproperties=f(11,True),color=orange,pad=9)
    ax.set_xlabel('已裁刀数    ·    第 4 刀共 '+format(int(g.n.iloc[-1]),',')+' 题',fontproperties=f(9),color=muted)
txt(.048,.402,'02    B11 下，当场交卷率在第 10 刀也出现跃升',12,navy,True)
ax=fig.add_axes([.084,.178,.404,.18]);grid(ax);ax.axvspan(9.7,10.3,color='#fdf0e8')
for (a,label),color in zip(arms.items(),colors):
    t=raw.query("bench=='ALL' & budget==11 & arm==@a & k<11")
    ax.plot(t.k,t.submit_pct,'o-',color=color,lw=1.95,ms=4,label=label)
ax.set_xlim(-.1,10.45);ax.set_xticks(range(11));ax.legend(ncol=2,fontsize=9,frameon=False,loc='upper left',labelcolor=navy)
ax.set_xlabel('已裁刀数  ·  分母为 B11 下走到该步的题数',fontproperties=f(10),color=muted)
txt(.544,.402,'03    最终 Macro 变化均未排除零差异',12,navy,True)
ax=fig.add_axes([.624,.178,.266,.18]);style(ax);ax.axvline(0,c='#93a6b6',lw=1.2,ls='--');ax.set_xlim(-2.1,2.52);ax.set_ylim(-.45,3.48)
for j,(a,col) in enumerate(zip(arms,colors)):
    row=e.query("bench=='ALL' & arm==@a").iloc[0]
    y=3-j;val=row.delta11minus5_pp
    ax.plot([row.lo,row.hi],[y,y],color=col,lw=2.2);ax.plot(val,y,'o',ms=7,color=col)
    ax.text(1.03,y,f'{val:+.2f}' if abs(val)>.005 else '≈ 0.00',color=col,weight='bold',fontsize=10,transform=ax.get_yaxis_transform(),va='center')
ax.set_yticks(range(4),list(arms.values())[::-1]);ax.set_xticks(range(-2,3))
ax.set_xlabel('B11 − B5，百分点  ·  横线为配对 95% 区间',fontproperties=f(10),color=muted)
txt(.048,.066,'上排每个点仅比较两套协议都走到该步的题，交卷包括弃答。满额后已不能继续裁图，因此不画强制终止点。',10,muted)
txt(.048,.033,'两套协议的 token 限制和补答规则也不同。图中是历史行为与分数对比，不能单独归因于剩余预算提示。',10,muted)
fig.savefig(p/'budget.png',dpi=155)
fig.savefig(p/'budget.pdf')
fig.savefig(p/'preview.png',dpi=82)
