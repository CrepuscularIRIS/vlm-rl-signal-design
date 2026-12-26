from data import P,pd,np
x=pd.read_csv(P/'lengths.csv.gz')
m=x.turn_lengths.str.split('|',expand=True,regex=False).fillna(0).astype(int).values
assert (m.sum(1)==x.total).all()
rows=[]
for k in [128,192,256,384,512,640,768,1024,1536,2048,3072,4096,6144,8192]:
    over=m>k
    pos=np.where(over.any(1),over.argmax(1),m.shape[1])
    keep=x.mx<=k
    spent=np.where(np.arange(m.shape[1])[None,:]<pos[:,None],m,0).sum(1)+k*(~keep)
    assert (spent<=x.total).all()
    t=x.assign(tokens=spent,ok=x.y*keep,submitted=x.submit*keep,cut=(~keep)|(x['trunc']==1),crops=np.minimum(pos,x.c),lost=x.y*(~keep))
    for arm,g in [('ALL',t),*t.groupby('arm')]:
        rows.append(dict(arm=arm,cap=k,n=len(g),lost=g.lost.sum(),correct=g.ok.sum(),accuracy=g.ok.mean()*100,macro=g.groupby('bench').ok.mean().mean()*100,submitted=g.submitted.sum(),submission=g.submitted.mean()*100,cut=g.cut.sum(),cut_pct=100*g.cut.mean(),crops=g.crops.mean(),mean_tokens=g.tokens.mean(),saved_pct=100*(1-g.tokens.sum()/g.total.sum())))
p=pd.DataFrame(rows)
p.to_csv(P/'fixed_prefix.csv',index=False,float_format='%.6f')
print(p[p.arm=='ALL'].round(3).to_string(index=False))
