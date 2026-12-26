from check import a,y,p,base,stats,defaultdict,json,np
train=[i for i,x in enumerate(a) if x['split']=='fit' and y[i]['N']>0]
def average(fold):
    by=defaultdict(list)
    for i in train:
        if p[i]['fold']!=fold:by[a[i]['family']].append(y[i]['N'])
    return np.mean([np.mean(v) for v in by.values()])
means={f:average(f) for f in range(-1,5)}
def read(i,model):
    return p[i]['more_cost__'+model]
def ids(i):return dict(family=a[i]['family'],uid=a[i]['uid'])
def cross(split):
    by=defaultdict(list)
    for i,r in enumerate(a):
        if r['split']==split and y[i]['N']>0:by[r['uid']].append(i)
    rows=[]
    for u,ii in by.items():
        if len(ii)<2:continue
        for i in ii:
            for j in ii:
                if i==j:continue
                n=y[i]['N']
                e={k:(v-n)**2 for k,v in dict(fixed=means[p[i]['fold']],own=read(i,'BGLPH'),own_base=read(i,'BGLP'),
                    other=read(j,'BGLPH'),other_base=read(j,'BGLP'),observed=y[j]['N'],other_no_gold=read(j,'BLPH'),other_no_gold_base=read(j,'BLP')).items()}
                rows.append(dict(**ids(i),**e,own_other=e['own']-e['other'],other_fixed=e['other']-e['fixed'],other_baseline=e['other']-e['other_base'],no_gold_diff=e['other_no_gold']-e['other_no_gold_base']))
    return stats(rows)
def fixed(tag):
    rows=[]
    for i,r in enumerate(a):
        if r['split']!='panel' or r['readout']!=tag: continue
        v=np.array([n for n,_ in y[i]['draws'] if n>0])
        if len(v)<2:continue
        one=float(2*np.var(v,ddof=1))
        loo=np.mean((v-(v.sum()-v)/(len(v)-1))**2)
        h=np.mean((v-read(i,'BGLPH'))**2)
        b=np.mean((v-read(i,'BGLP'))**2)
        c=np.mean((v-means[-1])**2)
        rows.append(dict(**ids(i),fixed=c,one=one,loo=loo,h=h,b=b,h_b=h-b,h_one=h-one,h_loo=h-loo,h_fixed=h-c))
    return stats(rows)
if __name__=='__main__':
    out={**{s:cross(s) for s in ('natural','fit')},**{s:fixed(s) for s in ('SFT','A','B','SG16')}}
    (base/'followup.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for s,r in out.items():
        print(s,{k:np.round(v,4).tolist() if '_' in k else round(v[0],4) if type(v)==list else v for k,v in r.items()})
