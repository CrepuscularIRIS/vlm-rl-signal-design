from data import P,pd
x=pd.read_csv(P/'lengths.csv.gz')
rows=[]
for a,b in [('D','B'),('D','I'),('I','B'),('B','A'),('P','B')]:
    u=x[x.arm==a].set_index('uid').join(x[x.arm==b].set_index('uid'),rsuffix='0',validate='1:1')
    assert len(u)==8296 and (u.bench==u.bench0).all()
    for sel,flag in [('truncated',(u['trunc']+u.trunc0)>0),('long640',(u.mx>640)|(u.mx0>640)),('all',u.y>=0)]:
        for v,r in u.groupby(flag):
            d=r.y-r.y0;td=r.total-r.total0
            rows.append(dict(pair=a+'-'+b,condition=sel,match=v,n=len(r),net=d.sum(),win=(d>0).sum(),loss=(d<0).sum(),macro_contribution_pp=100*(d.groupby(r.bench).sum().reindex(u.bench.unique(),fill_value=0)/u.groupby('bench').size()).mean(),tokens=td.sum(),average=td.mean(),contribution=td.sum()/len(u)))
t=pd.DataFrame(rows);t.to_csv(P/'pairs.csv',index=False,float_format='%.6f')
print(t.round(4).to_string(index=False))
