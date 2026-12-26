from analyze import arms
import collections,statistics,json
from statistics import mean
def stat(lo,hi):
    groups=collections.defaultdict(lambda:[[],[]])
    allsets=set()
    for _,step,q,y,c,_,delta,t,stock,z,allok,_ in arms['P']:
        if not lo<=step<=hi or t!='answer' or not z:continue
        assert len(z)==c
        allsets.add((step,q))
        groups[(step,q,y,allok)][int(c>1)].append(z)
    result={}
    for name in ['all','correct','wrong','allcorrect','notall']:
        inc=[]
        for (_,q,y,allok),(short,long) in groups.items():
            if not short or not long:continue
            if not dict(all=True,correct=y,wrong=not y,allcorrect=allok,notall=not allok)[name]:continue
            inc.append([mean(f(z) for z in rows) for rows,f in [(short,lambda z:z[0]),(long,lambda z:z[0]),(long,lambda z:mean(z[1:])),(long,lambda z:mean(z)),(long,lambda z:sum(z))]])
        result[name]=dict(n=len(inc),mean=[round(mean(a),4)for a in zip(*inc)],win=round(mean(x[0]>x[1]for x in inc),4))
    return result
json.dump({f'{a}-{b}':stat(a,b)for a,b in [(1,4),(5,10),(11,14),(14,14)]},open('within.json','w'),indent=2)
