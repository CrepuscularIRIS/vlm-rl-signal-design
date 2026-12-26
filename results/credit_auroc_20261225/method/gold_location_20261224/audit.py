from stats_loc import *
from datetime import datetime
from subprocess import run
def main():
 r=Path('records')
 run(['sha256sum','-c','plan.sha256'],check=True)
 run(['sha256sum','--quiet','-c','hashes.sha256'],cwd=r,check=True)
 assert len(list(r.glob('prop/*.json')))==len(list(r.glob('read/*.json')))==200
 for name in ['pre','cpu','run']+[m+str(j)for m in ['prop','read'] for j in range(4)]:
    assert (r/(name+'.exit')).read_text().strip()=='0'
 for f in ['gpu.py','panel.json','run.sh','env.sh','prepare.py']:assert sha(Path(f).read_bytes()) in (r/'run.log').read_text()
 dt=lambda s:datetime.fromisoformat((r/('gpu.'+s)).read_text().strip())
 print('wall',(dt('end')-dt('start')).total_seconds(),'GPU hours',(dt('end')-dt('start')).total_seconds()/900)
 d=pd.read_csv('labels.csv',float_precision='round_trip')
 x=pd.read_csv('frame.csv',float_precision='round_trip')
 assert set(x[x['sample']].id)==set(d.id) and len(x)==362 and x.chosen.sum()==146
 assert len(d)==d.id.nunique()==d.state.nunique()==200 and (d.L.abs()<=1).all()
 assert np.allclose(d.L,d.Vreal-d.Vswap) and np.allclose(d.J,d.Vreal-d.Uread)
 assert np.allclose(d.s,d['pos']*4*d.p*(1-d.p))
 for path,g in x.groupby('path'):
    g=g.sort_values('k');h=d[d.path==path]
    assert list(g.k)==list(range(1,int(g.depth.iloc[0])))
    assert (g.gate==1).any()
    for rule in ['s','pos','gate']:
        pick=g.iloc[g[rule].to_numpy().argmax()]
        assert pick.id==h[h[rule+'_pick']].id.item()
 for f in ['auroc','f4','original120']:
    u=pd.read_csv(f+'.csv');assert u.auc.between(0,1).all()
    print(f,len(u))
 a=pd.read_csv('auroc.csv')
 for y,key in [(1,'success'),(0,'failure')]:
    q=d[d.y==y];bad=q.L*(2*y-1)<0
    for m in ['gate','pos','s','u','d','odds']:
        for use in ['all','path']:
            lo,hi=q[bad],q[~bad]
            a1,b1=lo[m].to_numpy()[:,None],hi[m].to_numpy()[None,:]
            w=(1/lo.incl.to_numpy())[:,None]*(1/hi.incl.to_numpy())[None,:]
            w[w==16]=(216*215)/(54*53)
            if use=='path':w*=lo.path.to_numpy()[:,None]==hi.path.to_numpy()[None,:]
            if w.sum()==0:continue
            direct=np.average((a1>b1)+.5*(a1==b1),weights=w)
            calc=a[(a.scope==key)&(a['match']==use)&(a.score==m)&(a.target=='mis')].auc.item()
            assert abs(direct-calc)<1e-10
 print('verified')
if __name__=='__main__':main()
