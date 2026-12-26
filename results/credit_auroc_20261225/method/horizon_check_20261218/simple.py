from followup import *
import itertools
assert sum(1 for x in a if x['split']=='natural')==486
def simple(split):
    by=defaultdict(list);crossed=[];pairs=[]
    for i,r in enumerate(a):
        if r['split']==split and y[i]['N']>0:by[r['uid']].append(i)
    for u,ii in by.items():
        for i,j in itertools.permutations(ii,2):
            f=means[p[i]['fold']]
            n=y[i]['N']
            b=(read(j,'BLP')-n)**2
            eh=(read(j,'H')-n)**2
            own=(read(i,'H')-n)**2
            both=(read(j,'BLPH')-n)**2
            crossed.append(dict(**ids(i),fixed=(f-n)**2,base=b,h=eh,own=own,both=both,h_b=eh-b,h_both=eh-both,h_fixed=eh-(f-n)**2))
            if i<j and abs(a[i]['gold']-a[j]['gold'])<=.1 and np.abs(np.subtract(a[i]['p'],a[j]['p'])).sum()<=.2:
                d=n-y[j]['N']
                eh=(read(i,'H')-read(j,'H')-d)**2
                pairs.append(dict(**ids(i),hidden=eh,zero=d*d,diff=eh-d*d))
    return dict(crossed=stats(crossed),matched=stats(pairs))
res={s:simple(s) for s in ('natural','fit')}
for tag in ['SFT','A','B','SG16']:
    rs=[]
    for i,x in enumerate(a):
        if x['split']!='panel' or x['readout']!=tag:continue
        v=np.array([n for n,_ in y[i]['draws'] if n>0])
        if len(v)<2:continue
        eh=np.mean((v-read(i,'H'))**2);b=np.mean((v-read(i,'BLP'))**2)
        rs.append(dict(**ids(i),h=eh,base=b,h_base=eh-b))
    res[tag]=stats(rs)
(base/'simple.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
for k,v in res.items():print(k,v)
for i in (630,633,612,614): print(a[i]['key'],a[i]['gold'],a[i]['p_continue'],read(i,'H'),read(i,'BGLPH'),y[i]['N'],y[i]['Y'])
