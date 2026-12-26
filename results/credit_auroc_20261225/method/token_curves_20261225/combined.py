from decomposition import decompose
from measured import measured
from draw import *
def plot(s):
    f=head('同题重新生成，放宽单轮上限能改善交卷吗？','A51、B51、Immediate、Delay 逐题配对。固定最多 5 刀、整条 8,192 token。横轴为实测档位，连线仅用于阅读。','02     /     同题实测')
    txt(f,.055,.794,'●    核心样本    9 榜各 8 题 × 4 个模型，合计 288 条 / 档',13,green,True)
    txt(f,.52,.794,'●    压力样本    32 题 × 4 个模型，合计 128 条 / 档',13,red,True)
    u=s[s.arm=='ALL'].copy()
    u['flips']=u.wins+u.losses
    for i,(key,title,fmt,lo,hi) in enumerate([
         ('accuracy','严格正确率','{:.1f}%',20,65),('submit','交卷率','{:.1f}%',80,104),('cut_pct','截断率','{:.1f}%',-1,12),
         ('tokens','平均生成 token 数','{:.0f}',260,790),('crops','平均裁图次数','{:.2f}',2.5,4.45),('flips','相对宽松档的对错互换次数','{:.0f}',0,58)]):
        xx=.054+.309*(i%3);yy=.724-.325*(i//3)
        txt(f,xx,yy,title,15,ink,True)
        a=f.add_axes([xx+.032,yy-.24,.237,.21])
        a.grid(axis='y',color=pale)
        a.set_ylim(lo,hi)
        ks=sorted(u.cap.unique());labs=['宽松' if k==8192 else str(k) for k in ks]
        a.set_xticks(range(len(ks)),labs,fontproperties=ff(11));a.set_xlim(-.23,len(ks)-.77)
        if '%' in fmt:a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0f}%'))
        for name,col in [('core',green),('stress',red)]:
            v=u[u.scope==name].sort_values('cap')
            if key=='flips':
                v=v[v.cap!=8192]
                a.scatter([len(ks)-1],[v.base_old_flips.iloc[0]],marker='D',s=38,color=col)
                label(a,len(ks)-1,v.base_old_flips.iloc[0],str(v.base_old_flips.iloc[0]),col)
                a.set_xticks(range(len(ks)),labs[:-1]+['同档复评'],fontproperties=ff(11))
            line(a,np.arange(len(v)),v[key].values,col)
            for j,value in enumerate(v[key]):
                if key=='cut_pct' and value==0 and name=='stress' and u[(u.scope=='core')&(u.cap==ks[j])].cut_pct.iloc[0]==0:continue
                label(a,j,value,fmt.format(value),col,0,9,11)
    txt(f,.054,.075,'宽松档沿用整条剩余额度。右下角菱形比较原始 B5 与宽松复评，两次使用相同上限。交卷按 answer 计，包含弃答。',11,mut)
    txt(f,.054,.047,'同一道题经四个模型作答，不能当成四道独立题。压力样本按满裁、长输出或大图选取，不用于估算九榜平均收益。',11,mut)
    txt(f,.054,.019,'采样温度 0.7，top-p 为 1。重新生成可能在触及限制之前就走上不同路径。每档仅一次，分差同时包含生成波动。',11,mut)
    return f
s=measured()
f=diag();g=plot(s);save(g,'observed')
with PdfPages(P/'token_curves.pdf') as pdf:
    pdf.savefig(f);pdf.savefig(g);h=decompose();save(h,'parts');pdf.savefig(h)
