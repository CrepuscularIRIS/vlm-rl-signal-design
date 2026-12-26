from pair import *
def calc(tag):
    a=list(csv.DictReader((base/f'gate_{tag}.csv').open()))
    def col(k):return np.array([float(x[k]) for x in a])
    g,e,q,v,cy,f,mc=[col(k) for k in ('G','e','q','V','cy','F4','kind')]
    f=f/4;src=np.array([x['src'] for x in a])
    wc=q*(1-q);d=e*(1-e)
    rng=np.random.default_rng(20261218)
    r={}
    def cr(num,den,b):
        n=num[b].mean(1);z=den[b].mean(1)
        if np.mean(z>0)<.95:return None
        return [num.mean()/den.mean(),*np.quantile(n[z>0]/z[z>0],[.025,.975])]
    def group(m):
        w=wc[m];a=d[m];b=rng.integers(len(w),size=(10000,len(w)))
        return dict(n=len(w),mix=int(sum(w>0)),p_continue=e[m].mean(),net=ci((v-f)[m]),G=g[m].mean(),stopF=f[m].mean(),policy=v[m].mean(),
            no_base=cr((cy-e*v)[m],a,b),G_base=cr((cy-e*v-(q-e)*g)[m],a,b),natural=cr((cy-q*v)[m],w,b),
            supply={k:float((1-e[m]**k-(1-e[m])**k).sum()) for k in [8,16]},saturated=int(sum(np.minimum(e[m],1-e[m])<.01)))
    for key,m in [('all',g>=0),('low',g<1/3),('mid',(g>=1/3)&(g<2/3)),('high',g>=2/3),
        ('open',mc==0),('mc',mc==1),('overlap',(e>=.1)&(e<=.9)),('sat',np.minimum(e,1-e)<.01)]:
        r[key]=group(m)
    low=g<1/3;high=g>=2/3
    for name,t in [('pooled',g>=0),('mc',mc==1),*[(s,src==s) for s in sorted(set(src))]]:
        l=(v-f)[t&low];h=(v-f)[t&high]
        if len(l) and len(h):
            samp=lambda x:x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
            r['gap_'+name]=[len(l),len(h),l.mean(),h.mean(),l.mean()-h.mean(),*np.quantile(samp(l)-samp(h),[.025,.975])]
    return r
res={tag:calc(tag) for tag in ('SFT','A','B')}
dump('extra.json',res)
for k,v in res.items():
    print(k)
    for t in ['all','low','mid','high']:
        r=v[t];print(t,r['n'],r['mix'],np.round(r['net'],3),np.round(r['no_base'],3),np.round(r['G_base'],3),np.round(r['natural'],3) if r['natural'] else None, [round(n,2) for n in r['supply'].values()])
    for t in v:
        if t.startswith('gap'): print(t,np.round(v[t],3))
