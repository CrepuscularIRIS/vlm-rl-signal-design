from echo import *
out=[]
for tag in ['ia51','da51','ib51','db51']:
 x=read('../evidence_return_20261224/'+tag+'_slots.csv').query('mc==True').copy()
 x['w']=4*x.P1*(1-x.P1)*x.raw_positive.fillna(0)
 x['half']=x.j//4
 h=x.groupby(['fam','half']).mean(numeric_only=True).reset_index()
 h['L']=(h.R-h.C).values.reshape(-1,2)[:,::-1].ravel()
 h['v']=h.L*h.w
 z=h.groupby('fam').agg({'w':'sum','v':'sum','L':'sum'}).sort_values('w',ascending=False)
 for n in [0,1,3,5,10]:
    t=z.iloc[n:]
    out.append(dict(tag=tag,removed=n,eff=t.w.sum()**2/(t.w**2).sum(),maxshare=t.w.max()/t.w.sum(),sumshare=t.w.sum()/z.w.sum(),offset=t.v.sum()/t.w.sum()-t.L.mean()/2))
u=pd.DataFrame(out)
print(u.round(4).to_string(index=False))
u.to_csv('leverage.csv',index=False)
