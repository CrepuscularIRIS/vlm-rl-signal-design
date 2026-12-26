import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ink='#182E46';blue='#3268AA';green='#007a6c';grey='#76879c'
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP'],'text.color':ink,'axes.labelcolor':ink,'font.size':11,'axes.unicode_minus':False,'xtick.color':ink,'ytick.color':ink})
def figure():
 fig=plt.figure(figsize=(12.4,6.8),dpi=118,facecolor='white')
 fig.text(.04,.92,'同一批动作，允许继续裁图会改变信用判断吗？',fontsize=19,weight='bold')
 fig.text(.04,.86,'旧门控命中且预算未耗尽   /   65 条成功、42 条失败轨迹   /   原图族配对重抽 5,000 次',fontsize=11,color=grey)
 df=pd.read_csv('paired_auc.csv')
 d=df[(df.scope=='old_open')&(df['match']=='all')&(df.target=='mis')].set_index(['reader','y','score'])
 names=['u','amountG','Odds','echoG','echoOdds']
 labels=['不确定性 U','正涨幅','对数赔率差','U × 正涨幅','U × 有界赔率增幅']
 for k,(title,reader) in enumerate([('独立 SFT · 统一文字','sft'),('原策略 B16 · 原请求','actor')]):
    for j,y in enumerate([1,0]):
        a=fig.add_axes([.16+j*.43,.51-.321*k,.36,.235])
        a.axvline(.5,color='#b7c0cd',ls='--',lw=1,zorder=1)
        for i,n in enumerate(names):
            z=d.loc[(reader,y,n)]
            for dy,mu,l,h,c in [(-.14,z.forced,z.flo,z.fhi,blue),(.14,z.free,z.rlo,z.rhi,green)]:
                a.plot([l,h],[i+dy]*2,c=c,lw=1.35,alpha=.76)
                a.scatter(mu,i+dy,s=25,c=c,zorder=5)
            a.text(.982,i,f'{z.forced:.3f}   {z.free:.3f}',ha='right',va='center',fontsize=9,color=ink,bbox=dict(boxstyle='square,pad=.13',fc='white',ec='none',alpha=.92))
        a.set(ylim=(4.55,-.55),xlim=(0,1),xticks=[.1,.3,.5,.7,.9],yticks=range(5),yticklabels=labels if j==0 else ['']*5)
        a.tick_params(length=0,labelsize=9.8,labelbottom=(k==1))
        a.spines[:].set_visible(False)
        if k==0:a.set_title(['成功中找负贡献','失败中找正贡献'][j],loc='left',pad=12,fontsize=13,weight='bold')
        if j==0:fig.text(.021,.627-k*.321,title,fontsize=10,va='center',rotation=90,color=grey)
        for h in [.5,1.5,2.5,3.5]:a.axhline(h,lw=.7,color='#e9edf0',zorder=-2)
 fig.text(.04,.092,'●  强制交卷',color=blue,weight='bold');fig.text(.16,.092,'●  自主续裁',color=green,weight='bold')
 fig.text(.29,.092,'横线为 95% 区间，右侧数字依次为强制、自主。虚线为随机水平 0.5。',fontsize=10)
 fig.text(.04,.039,'高 AUROC 表示更易识别与原终局异号的前刀。两行同时改变了读者与文字，不能拆出单独的文字效应。',color=grey,fontsize=10)
 fig.savefig('comparison.png')
def power():
 s=pd.read_csv('scenarios.csv')
 fig,axes=plt.subplots(1,2,figsize=(11,4.3),dpi=120)
 fig.subplots_adjust(left=.07,right=.98,bottom=.21,top=.77,wspace=.23)
 fig.text(.045,.899,'每侧采 K 条独立后缀，什么时候能认出贡献方向？',weight='bold',fontsize=15)
 for z,a in enumerate(axes):
    for i,(gap,color) in enumerate(zip([.05,.1,.2,.3],['#9caac0',blue,green,'#bb5737'])):
        t=s[(s.gap==gap)&(s.K<=128)]
        a.plot(t.K,t[['correct','reproduce'][z]],color=color,label=f'{100*gap:.0f} pp',lw=2)
    a.set_xscale('log',base=2)
    a.set(xticks=[1,2,4,8,16,32,64,128],xticklabels=[1,2,4,8,16,32,64,128],xlim=(1,128),ylim=(.48,1.015))
    a.grid(axis='y',color='#e8edf2')
    a.spines[['top','right','left']].set_visible(False);a.spines['bottom'].set_color('#bac4cc')
    a.axvline(8,ls='--',color='#bcc1c8')
    a.set_title(['一次估计方向正确的概率','两次估计同向的概率'][z],loc='left',fontsize=11)
    a.tick_params(length=0,labelsize=9)
 axes[0].legend(loc='upper left',ncol=2,fontsize=8,frameon=False)
 fig.text(.05,.049,'横轴为每侧 K 值。假设两臂成功率对称分布于 0.5 两侧，图例为给定差距，平局随机打破。曲线来自二项分布计算。',fontsize=9,color=grey)
 fig.savefig('power.png')
if __name__=='__main__':
 power()
 figure()
