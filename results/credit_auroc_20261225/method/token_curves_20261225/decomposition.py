from draw import *
def decompose():
    x=pd.read_csv(P/'lengths.csv.gz')
    m=x.turn_lengths.str.split('|',expand=True,regex=False).fillna(0).astype(int).values
    x['req']=np.where(np.arange(m.shape[1])[None,:]<x.c.values[:,None],m,0).sum(1)
    x['rejected']=x.total-x['last']-x.req
    x['tail']=(x['last']-640).clip(lower=0);x['short']=x['last']-x['tail']
    assert (x.rejected>=0).all()
    arms=list('ABIDP');names=['A51','B51','Immediate','Delay','Positive Delay']
    u=x.groupby('arm')[['c','total','req','rejected','last','short','tail']].mean().loc[arms]
    u.to_csv(P/'token_parts.csv',float_format='%.6f')
    print(u.to_string())
    f=head('Delay 少裁了图，省下的 token 去了哪里？','同一批 8,296 题。每题固定计一次，包含失败和截断。统计的是生成 token，不含输入、视觉编码和等待时间。','03     /     B5 正式评测')
    txt(f,.052,.79,'A    每题平均生成量',16,ink,True)
    a=f.add_axes([.16,.512,.77,.223]);a.grid(axis='x',color=pale)
    y=np.arange(5);start=np.zeros(5)
    for key,col,n in [('req',green,'已执行裁图请求'),('rejected','#adbac5','超预算请求'),('short',blue,'末轮前 640'),('tail',red,'末轮超过 640 的部分')]:
        w=u[key].values
        a.barh(y,w,left=start,color=col,height=.58,label=n)
        if key!='rejected':
            for j,val in enumerate(w):a.text(start[j]+val/2,j,f'{val:.1f}',va='center',ha='center',color='white',fontsize=11,fontweight='bold')
        start+=w
    for j,v in enumerate(start):a.text(v+6,j,f'{v:.1f}',va='center',fontsize=11,fontweight='bold',color=ink)
    a.set_yticks(y,names);a.invert_yaxis();a.set_xlim(0,575)
    a.legend(loc='lower right',bbox_to_anchor=(1,1.01),ncol=4,frameon=False,prop=ff(11))
    t=pd.read_csv(P/'fixed_prefix.csv')
    for i,(key,title,sub) in enumerate([('mean_tokens','B    模拟单轮上限与平均生成量','所有轨迹均保留超限前的消耗，超限即停。'),('macro','C    模拟单轮上限与九榜 Macro','原先答对但生成超限的题记错。未重新生成。')]):
        a=panel(f,.052+i*.483,.422,title,sub,h=.218)
        a.set_xscale('log',base=2);ticks=[256,640,1024,2048,4096,8192]
        a.set_xticks(ticks,list(map(str,ticks)))
        a.axvline(640,color=mut,ls=':',lw=1)
        for arm,col,name,marker in zip(arms,[mut,blue,green,red,gold],names,['s','o','^','D','v']):
            v=t[(t.arm==arm)&(t.cap>=256)]
            line(a,v.cap,v[key],col,name,marker,lw=2)
        if key=='macro':a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.1f}%'))
        a.set_xlabel('模拟单轮上限（token）',fontproperties=ff(10))
    f.legend(*a.get_legend_handles_labels(),ncol=5,loc='lower center',bbox_to_anchor=(.5,.05),frameon=False,prop=ff(11))
    txt(f,.052,.022,'由 Immediate 到 Delay，执行裁图的请求少用 57.3 token / 题，末轮多用 24.2，其中 22.8 来自超过 640 的部分。其余差额来自超预算请求。',11,mut)
    return f
if __name__=='__main__':save(decompose(),'parts')
