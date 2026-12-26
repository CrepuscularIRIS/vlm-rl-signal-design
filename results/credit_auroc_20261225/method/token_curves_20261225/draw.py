from data import P,pd,np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter,NullLocator
from matplotlib.backends.backend_pdf import PdfPages
ff=lambda s,b=False:FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size=s)
ink='#162f45';mut='#4e6679';green='#008575';red='#cc4a34';blue='#2b61ac';pale='#dfE8ed';gold='#b17712'
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':pale,'axes.labelcolor':mut,'xtick.color':mut,'ytick.color':mut,'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'axes.axisbelow':True})
def txt(f,x,y,s,size=12,col=ink,b=False,**kw):
    f.text(x,y,s,fontproperties=ff(size,b),color=col,**kw)
def head(title,sub,num):
    f=plt.figure(figsize=(15,10.5),facecolor='white')
    txt(f,.052,.953,'VLM AGENT    /    HARNESS                                     '+num,11,green,True)
    txt(f,.052,.901,title,25,ink,True)
    txt(f,.052,.862,sub,13,mut)
    f.add_artist(plt.Line2D([.052,.953],[.839,.839],transform=f.transFigure,color=pale,lw=1.2))
    return f
def panel(f,x,y,title,sub,off=.034,w=.386,h=.217):
    txt(f,x,y,title,16,ink,True)
    txt(f,x,y-.034,sub,11,mut)
    a=f.add_axes([x+off,y-.063-h,w,h]);a.grid(axis='y',color=pale,lw=.8)
    a.tick_params(length=0,pad=6);return a
def line(a,x,y,col,label='',marker='o',lw=2.6,ls='-'):
    a.plot(x,y,c=col,lw=lw,marker=marker,ms=5.5,label=label,linestyle=ls)
def label(a,x,y,t,col,dx=0,dy=9,sz=11,ha='center'):
    a.annotate(t,(x,y),xytext=(dx,dy),textcoords='offset points',ha=ha,color=col,fontproperties=ff(sz,True))
def legend(a,loc='upper right',n=1):
    a.legend(loc=loc,frameon=False,prop=ff(10.5),ncol=n,columnspacing=1.1,handlelength=1.6,handletextpad=.5,borderaxespad=.1)
def save(f,name):
    f.savefig(P/(name+'.png'),dpi=170)
    f.savefig(P/(name+'.pdf'))
    f.savefig(P/(name+'_small.png'),dpi=80)
def diag():
    x=pd.read_csv(P/'lengths.csv.gz')
    train=pd.read_csv(P/'train.csv')
    z=pd.read_csv(P/'thresholds.csv').query('bench=="ALL"').groupby('k').sum(numeric_only=True)
    f=head('640 token 卡住了哪一轮？','旧 Action 训练在首轮出现集中截断。五个 Step 51 模型评测时，超过 640 的长输出几乎都在末轮。','01     /     训练与评测分开看')
    a=panel(f,.052,.792,'A    训练  ·  旧 Action 的首轮截断率','每步按题源统计，灰底为第 33–42 步。图例给出这十步的合计比例。')
    a.axvspan(33,42,color='#edf2f6')
    for src,col,name in [('vp',red,'VP'),('mme',blue,'MME'),('zwz2',green,'ZwZ2')]:
        q=train[(train.arm=='Action')&(train.source==src)]
        late=q[q.step>=33]
        line(a,q.step,q.pct,col,f'{name}   {100*late.early.sum()/late.n.sum():.2f}%',None,2.4)
    a.set(xlim=(1,42),ylim=(-2,82),xticks=[1,8,12,16,20,24,28,32,36,42],yticks=[0,20,40,60,80])
    a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0f}%'))
    legend(a,'upper left')
    a.axvline(20,ls=':',color=mut);label(a,20,39,'第 20 步',mut,-7,0,10,'right')
    a.set_xlabel('训练步数',fontproperties=ff(10))
    a=panel(f,.535,.792,'B    B5 评测  ·  哪些轮次超过阈值？','统计超过阈值的轨迹数，纵轴压缩大数值。单条轨迹可同时计入两类。')
    a.set_xscale('log',base=2);a.set_yscale('symlog',linthresh=10)
    a.axvline(640,color=mut,ls=':',lw=1.4)
    for key,c,n in [('last_over',red,'末轮输出'),('tool_over',green,'已执行裁图请求')]:
        line(a,z.index,z[key],c,n)
    ticks=[128,256,640,1024,2048,4096,8192]
    a.set_xticks(ticks,list(map(str,ticks)))
    a.set_yticks([0,10,100,1000,5000],['0','10','100','1,000','5,000'])
    a.set_ylim(-1.3,9500)
    label(a,640,919,'919',red);label(a,640,0,'0',green,8,9)
    a.set_xlabel('单轮阈值（token）',fontproperties=ff(10));legend(a,'upper right')
    a=panel(f,.052,.403,'C    不同榜单的长输出成本相差很大','任一轮超过 640 即计为长轨迹。按各榜的总轨迹数和生成 token 数分别计算。',off=.079,w=.333,h=.212)
    r=x.assign(long=x.mx.gt(640),tail=x.total*x.mx.gt(640)).groupby('bench').agg(n=('uid','size'),pct=('long','mean'),tail=('tail','sum'),total=('total','sum'))
    r['cost']=r['tail']/r.total
    r=r.sort_values('cost',ascending=False)
    r.to_csv(P/'bench.csv')
    names=dict(hrbench_4k='HR 4K',hrbench_8k='HR 8K',mme_lite='MME',mmmu_pro='MMMU-Pro',o3bench='O3',treebench='TreeBench',visualprobe_hard='VP-Hard',vstar='V*',worldbench='WorldBench')
    i=np.arange(len(r));a.grid(False);a.grid(axis='x',color=pale)
    a.hlines(i,r.pct*100,r.cost*100,color='#bbd0d4',linewidth=3)
    a.scatter(r.cost*100,i,s=52,color=red,label='生成 token 占比',zorder=4)
    a.scatter(r.pct*100,i,s=31,color=green,label='轨迹占比',zorder=5)
    for j,(_,row) in enumerate(r.iloc[:2].iterrows()):
        label(a,100*row.cost,j,f'{100*row.cost:.1f}%',red,7,-4,10,'left')
        label(a,100*row.pct,j,f'{100*row.pct:.1f}%',green,-7,-4,10,'right')
    a.set_yticks(i,[names[k] for k in r.index]);a.set(xlim=(-1,57),ylim=(8.65,-.6))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.0f}%'));legend(a,'lower right')
    a=panel(f,.535,.403,'D    固定原输出  ·  超限立即判错的代价','横轴为模拟单轮上限。数字为少保留的正确答案数，未重新生成。',h=.212)
    t=pd.read_csv(P/'fixed_prefix.csv').query('arm=="ALL" and cap>=256')
    a.set_xscale('log',base=2);a.set_xticks(ticks[1:],list(map(str,ticks[1:])))
    a.set_ylim(-16,470);a.axvline(640,color=mut,ls=':',lw=1.4)
    line(a,t.cap,t.lost,blue);a.fill_between(t.cap.values,0,t.lost.values,color=blue,alpha=.065)
    for k in ticks[1:]:label(a,k,t[t.cap==k].lost.iloc[0],str(t[t.cap==k].lost.iloc[0]),blue)
    a.set_xlabel('单轮上限（token）',fontproperties=ff(10))
    txt(f,.052,.039,'训练 A 为旧 BBox + Source 实验，与 A51 不同。评测 B–D 合并 A51、B51、Immediate、Delay 和 Positive Delay，每臂 8,296 题，共 41,480 条轨迹。',10.5,mut)
    txt(f,.052,.015,'B5 最多裁 5 次，整条最多生成 8,192 token。最后一轮含已提交、未提交及截断输出。固定输出模拟仅衡量现有正确答案对长度的依赖。',10.5,mut)
    return f
if __name__=='__main__':save(diag(),'diagnosis')
