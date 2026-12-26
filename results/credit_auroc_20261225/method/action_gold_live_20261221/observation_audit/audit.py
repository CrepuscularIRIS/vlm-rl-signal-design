from read import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
assert len(a)==42*2048 and (d.groupby(['q','arm']).size()==8).all()
assert d.groupby('q').s.nunique().max()==1 and d.q.nunique()==42*256 and d.groupby('q').gold.nunique().max()==1
assert d[d.s.eq(1)].groupby(['arm','q','n','proc','term','c','y','pol']).size().unstack(0).fillna(0).min(axis=1).sum()==2048
assert d[d.c==0].groupby('q').inp.nunique().max()==1
assert (a[a.f].n==640).all() and (a[a.f].pol==0).all() and (a[a.f].status=='baseline').all()
assert a.turns.sum()==0 and v.f.sum()==2236 and v.later.sum()==49
assert ((v.y.sum(),w[w.arm=='B0'].y.sum())==(11781,12847))
for t in a[a.bt.notna()].itertuples():
 assert len(t.box)==len(t.z)==len(t.source)==t.c and t.source[0]==0 and sum(t.box)+sum(t.source)<=t.pol
p=a.copy()
p['fail']=p.groupby('q').f.transform('sum')
p['hit']=p.groupby('q').y.transform('sum')
p['valid']=8-p.groupby('q').ex.transform('sum')
p['cat']=np.select([p.hit.eq(0),p.hit.eq(p.valid)],['miss','hit'],default='mix')
p['u']=p.z.str[0]
p['m']=p.u*p.bt/p.pol
p['l1']=p.m.abs()
p['adj']=(p.n-p.box.map(lambda x: sum(x) if x else np.nan)-p.source.map(lambda x: sum(x) if x else np.nan))/(1+p.c)
p['long']=p.bt>20
p['pos']=p.u>0
p['clip']=p.u.eq(5)
p['no']=(p.stock+p.delta)==0
p['bb']=p.apply(lambda t:sum(abs(j)*k for j,k in zip(t.z,t.box or [])),axis=1)
p['src']=p.apply(lambda t:sum(abs(j)*k for j,k in zip(t.z,t.source or [])),axis=1)
rows=[]
for (s,b),g in p.groupby(['s','b']):
 t=g[g.bt.notna()]
 rows.append(dict(step=s,bench=b,n=len(g),length0=g.f.sum(),length_rate=g.f.mean(),later=g.later.sum(),scored=len(t),bbox_median=t.bt.median(),long=t.long.sum(),long_rate=t.long.mean(),other_median=t.adj.median(),box_l1=t.bb.sum(),source_l1=t.src.sum(),first_l1=t.l1.mean()))
df=pd.DataFrame(rows)
df.to_csv(base/'steps.csv',index=False)
x=p[p.b.ne('zwz2')&p.bt.notna()]
for i,j in [(1,8),(17,19),(20,21),(22,24),(33,42)]:
 g=x[x.s.between(i,j)]
 print(i,j,len(g),g.long.sum(),g.bt.median(),round(g.adj.median(),2),round(g.bb.sum()/(g.bb.sum()+g.src.sum()),4),round(g.l1.mean(),4),p[p.s.between(i,j)&p.b.ne('zwz2')].f.sum())
g=x[x.s.between(17,24)].groupby(['q','long'])[['u','m','l1','y','c']].mean().unstack().dropna()
print(len(g),g.mean().round(5).to_dict())
k=x[(x.s>=33)&(x.fail>0)]
print(k.groupby('cat').agg({'q':['size','nunique'],'no':'sum','pos':'sum','clip':'sum','long':'sum','m':'mean','l1':'mean','u':'mean'}).round(3).to_string())
print('remaining',p[(p.s>=33)&(p.fail>0)&(p.b!='zwz2')].groupby(['term']).size().to_dict())
print('f',v.f.sum(),'cohort',v[v.f].q.nunique(),'n',len(v))
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#172639','axes.labelcolor':'#425671','xtick.color':'#425671','ytick.color':'#425671'})
fig,axs=plt.subplots(2,1,figsize=(10,6.3),sharex=True)
fig.subplots_adjust(left=.09,right=.965,top=.80,bottom=.16,hspace=.39)
fig.text(.062,.937,'首刀坐标变长，随后首轮截断增加',fontsize=18,weight='bold')
fig.text(.063,.884,'A  ·  BBox + source   /   训练第 1–42 步   /   两幅图的分母不同',color='#52657c',fontsize=10)
for i,(col,title) in enumerate([('long_rate','首刀坐标超过 20 个 token 的比例（仅有坐标记录的轨迹）'),('length_rate','首轮生成满 640 个 token 且未执行裁图的比例（所有轨迹）')]):
 ax=axs[i]
 ax.set_title(title,loc='left',fontsize=11,pad=9)
 ax.set_axisbelow(True)
 ax.grid(axis='y',color='#e1e7ed')
 ax.axvspan(20,22,color='#f8ead2',zorder=-1)
 for b,color in [('vp','#b54822'),('mme','#116889'),('zwz2','#639344')]:
  g=df[df.bench==b]
  ax.plot(g.step,g[col],lw=2.2,color=color,label=b.upper())
 ax.set_ylim(-.022,1.025 if i==0 else .82)
 ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
 ax.tick_params(length=0,pad=7)
 ax.set_xticks([1,5,10,15,20,22,25,30,35,40,42])
 ax.set_xlim(1,42)
axs[0].legend(loc='upper left',ncol=3,frameon=False,fontsize=9)
fig.text(.063,.036,'浅色带为第 20–22 步。20 取自前 8 步 MME 和 VP 的坐标长度上界。截断正文缺失，无法确定截断时正在写哪个字段。',fontsize=9,color='#52657c')
fig.savefig(base/'trend.png',dpi=175)
cases=['P2:mme:mme_18316','P2:vp:visual_probe_train_3604.jpg','P2:vp:visual_probe_train_834.jpg','P2:vp:visual_probe_train_4980.jpg']
notes=['白色杆上第一行黑字，正确选项为 B。','计数题，标准答案为 six。','读取黄色建筑墙上第三行文字，标准答案为 SCHJOTT。','询问 bryd 的颜色，标准答案为 Black。']
with (base/'cases.zh.md').open('w') as f:
 def line(s=''): print(s,file=f)
 line('# 四组同题采样 · §4.4 独立选刀主检验及训练主终点新增 0 次')
 line('\n[返回诊断](REPORT.zh.md) · 训练日志复算，历史复用次数未核全。每题每臂 8 条，i 是该步日志行标识，不跨臂配对。每行的序列按刀排列。生成数为整轨迹的生成 token 数。基础优势为 stock + B0。坐标、图源列只计过程掩码覆盖的 token 个数，首刀图源固定且不计分。横线表示无该项记录，不能解释为数值 0。Gold 差分在 MME 使用选项概率，在 VP 使用每 token 平均对数概率。')
 def seq(xs,fm=''):return ' / '.join(format(e,fm) for e in xs) if xs else '—'
 for q,note in zip(cases,notes):
  t=d[d.q==q]
  line(f'\n## Step {t.s.iloc[0]} · {q}\n\n{note}\n')
  for arm,g in t.groupby('arm'):
   line(f'**{arm}** 答对 {g.y.sum()}/8，首轮截断 {g.f.sum()}，回图后截断 {g.later.sum()}。\n')
   line('| i | 终止 | 刀 | 生成 | 损失 token | 答案 | 对 | 基础优势 | 坐标 | 图源 | Gold 差分 | 每 token 增量 |')
   line('|---:|---|---:|---:|---:|---|---:|---:|---|---|---|---|')
   for r in g.itertuples():
    line(f'| {r.i} | {r.term} | {r.c} | {r.n} | {r.pol} | {r.ans or "—"} | {r.y} | {r.stock+r.delta:.3f} | {seq(r.box)} | {seq(r.source)} | {seq(r.r,"+.5f")} | {seq(r.z,"+.3f")} |')
   line()
