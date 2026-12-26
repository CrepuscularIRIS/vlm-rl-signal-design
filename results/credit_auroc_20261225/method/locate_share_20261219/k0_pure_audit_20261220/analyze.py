import gzip,json,collections,statistics
from statistics import mean
rows=[json.loads(x) for x in gzip.open('rollouts.jsonl.gz')]
arms={a:[x for x in rows if x[0]==a] for a in 'ABKP'}
groups={a:collections.Counter((x[1],x[2]) for x in rr) for a,rr in arms.items()}
assert len(groups['P'])==14*256 and set(groups['P'].values())=={8}
assert all(count==groups['P'] for count in groups.values())
assert not any(x[5] or x[6] for x in arms['P'])
def report(r):
    n=len(r)
    return dict(n=n,crops=mean(x[4] for x in r),Y=mean(x[3]for x in r),hist=[sum(x[4]==i for x in r)for i in range(6)],b0=sum(x[6]!=0 for x in r),one_answer=sum(x[4]==1 and x[7]=='answer'for x in r),one_correct=sum(x[4]==1 and x[3]for x in r),answer=sum(x[7]=='answer'for x in r))
def times(start,end):
    return {a:report([x for x in rr if start<=x[1]<=end])for a,rr in arms.items()}
def credit(r):
    def analyze(v):
        return dict(n=len(v),positive=mean(k>0 for k in v),avg=mean(v))
    return dict(first=analyze([x[9][0] for x in r if x[9]]),later=analyze([k for x in r for k in x[9][1:]]))
def decompose(start,end):
    # Unconditional E[C] = sum P(C >= j), 1<=j<=5.
    tab=times(start,end)
    return {a:[sum(tab[a]['hist'][i:])-sum(tab['P']['hist'][i:]) for i in range(1,6)]for a in 'ABK'}
d=dict(steps={j:times(j,j)for j in range(1,15)},last4=times(11,14),all=times(1,14),saved_depth=decompose(11,14),latest_saved_depth=decompose(14,14))
for name,rr in [('early', [x for x in arms['P'] if x[1]<=4]),('recent',[x for x in arms['P']if x[1]>=11]),('step14',[x for x in arms['P']if x[1]==14])]:
    d[name+'_credit']={k:credit([x for x in rr if k=='any' or x[11]==k]) for k in ['any','G2','G4']}
    d[name+'_credit']['all_correct']=credit([x for x in rr if x[10]])
    d[name+'_credit']['beyond1']=credit([x for x in rr if len(x[9])>=2])
if __name__ == "__main__": print(json.dumps(d,indent=2))
