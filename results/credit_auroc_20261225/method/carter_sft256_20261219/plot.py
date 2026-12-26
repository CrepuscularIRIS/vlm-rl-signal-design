from analyze import D,np
import pandas as pd
from sklearn.metrics import roc_curve,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
F=lambda n:FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=n)
p=pd.read_csv(D/'predictions.csv');p=p[p['mode']=='valid8']
m=pd.read_csv(D/'metrics.csv')
m=m[(m['mode']=='valid8')&(m.subset=='all')&(m.model=='all_layers')]
fig,axs=plt.subplots(1,2,figsize=(11,5.25))
fig.subplots_adjust(left=.075,right=.974,top=.77,bottom=.19,wspace=.25)
fig.text(.054,.914,'CARTER 工具需求探针    /    本地冻结 SFT',fontproperties=F(17),color='#17344b')
fig.text(.055,.84,'每题 8 条有效禁裁回答，按题五折交叉验证。正类为八答全错，k 为答对次数。',fontproperties=F(10),color='#415769')
a,b=axs
for ax in axs:
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['left','bottom']].set_color('#9aaab4')
 ax.tick_params(colors='#496077',labelsize=9,length=0,pad=5)
 ax.grid(color='#e6ecf0',linewidth=.6)
q=p[(p.k==0)|(p.k>=4)]
a.plot([0,1],[0,1],c='#a8b3bb',ls='--',lw=1)
for k,name,c in [('all_layers','全层','#006978'),('last_layer','末层','#6279aa'),('gold','1 − Gold（需金标）','#bf5a14')]:
 f,t,_=roc_curve(q.k==0,q[k]);a.plot(f,t,color=c,lw=2,label=f'{name}   {roc_auc_score(q.k==0,q[k]):.3f}')
a.set(xlim=(-.01,1.01),ylim=(-.01,1.01));a.set_xlabel('假阳性率',fontproperties=F(10));a.set_ylabel('真阳性率',fontproperties=F(10))
a.legend(loc='lower right',prop=F(9),framealpha=.96,edgecolor='none')
a.set_title('主比较   ·   k = 0 对 k ≥ 4',fontproperties=F(12),loc='left',color='#142e46')
b.set_title('改变测试筛选标准后的 AUROC',fontproperties=F(12),loc='left',color='#142e46')
x=np.arange(len(m))
b.fill_between(x,m.lo.values,m.hi.values,color='#e3f2ee')
b.plot(x,m.auroc.values,'o-',color='#006978',label='本地全层探针及 95% 区间')
b.plot(x,m.within_source.values,'s:',color='#6555a1',label='本地全层探针（仅同题源配对）')
b.plot(x[1:],[.8624,.8735,.8833,.8939,.9036],'o--',color='#bf5a14',label='CARTER 原文表 3')
b.set_xticks(x,['≥'+str(v) for v in m.m]);b.set_xlabel('负类至少答对几次',fontproperties=F(10));b.set_ylim(.25,1.02)
b.legend(loc='lower right',prop=F(9),framealpha=.96,edgecolor='none')
fig.text(.054,.043,'原论文与本地的权重、题源及拆分不同，曲线只供比较测量口径。',fontproperties=F(9.5),color='#506576')
fig.savefig(D/'ROC.png',dpi=185);fig.savefig(D/'preview.png',dpi=85)
