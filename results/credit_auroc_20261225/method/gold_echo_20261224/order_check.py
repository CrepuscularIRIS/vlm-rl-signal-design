from regrade import *
from sklearn.metrics import roc_auc_score
def trace_rows(folder,m):
 files=list(Path(folder,m).glob('*.json'))
 z=[]
 for f in files:
    d=json.load(open(f));rid=d['id']
    for r in d['res']:
        idx=(r['trace'][0]['seed']//10000)%300
        for n,v in enumerate(r['trace']):
            assert v['seed']>=510000000
            p,e=parse(v,r['base']+n,r['arm']=='force')
            j=d['keys'].index(r['key'])
            z.append(dict(id=rid,mode=m,seed=v['seed'],rep=r['rep'],idx=idx,world='stop' if r['key']=='stop' else ('true' if j<4 else 'swap'),slot=idx//4%(2 if 'order' in v else 3),k=r['base'],j=j,arm=r['arm'],n=n,first=n==0,init_order=(v['order'][0]+.5)/v['order'][1] if 'order' in v else np.nan,err=int(bool(e) or v['finish']!='stop'),end_err=int(r['end']!='answer'),tokens=len(v['ids']),sig=sha256(bytes(str(v['ids']),'utf-8')).hexdigest()))
 return pd.DataFrame(z)
def analyze(folder,name):
 x=pd.concat([trace_rows(folder,m) for m in ['sft','actor']])
 a=x[x['first']&(x.world!='stop')].copy()
 for cols,fn in [(['mode','arm','slot'],'slot'),(['mode','arm','world'],'side'),(['mode','arm','j'],'index')]:
    y=a.groupby(cols).agg(n=('id','size'),first_error=('err','mean'),end_error=('end_err','mean'),avg_order=('init_order','mean'),length=('tokens','mean')).reset_index()
    y.to_csv(name+'_'+fn+'.csv',index=False)
    if fn!='index':print(name,fn,y.round(4).to_string(index=False))
 return x
def main():
 p=analyze('continuation/records','ordered');q=analyze('balanced/records','balanced')
 keys=['mode','arm','seed']
 a=p[p['first']].merge(q[q['first']],on=keys,suffixes=['_o','_b'],validate='1:1')
 assert len(a)==p['first'].sum()==q['first'].sum()
 for k in ['id','j','rep']:assert (a[k+'_o']==a[k+'_b']).all()
 a['equal']=a.sig_o==a.sig_b
 a['fix']=(a.err_o>a.err_b);a['hurt']=(a.err_o<a.err_b)
 u=a.groupby(['mode','arm','slot_o']).agg(n=('seed','size'),exact=('equal','mean'),err_old=('err_o','mean'),err_bal=('err_b','mean'),repair=('fix','sum'),new=('hurt','sum')).reset_index()
 u.to_csv('order_matched.csv',index=False);print(u.round(4))
 assert len(q)==len(q.drop_duplicates(keys))
 z=q[q.world!='stop'].assign(chunk=lambda v:(v.init_order*4).astype(int)).groupby(['mode','arm','first','chunk']).agg(n=('seed','size'),err=('err','mean')).reset_index()
 z.to_csv('order_quartile.csv',index=False);print(z.round(3))
if __name__=='__main__':main()
