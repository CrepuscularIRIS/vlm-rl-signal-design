from pathlib import Path
import sys
sys.path.insert(0,str(Path('../gold_location_20261224').resolve()))
from stats_loc import auc,boot,ci,ratio,np,pd
def read(name):
 return pd.read_csv(name,float_precision='round_trip')
def scores(q):
 x=q.copy()
 a,p,b=x.a,x.p,x.b
 assert (x[['a','p','b']].min().min()>0 and x[['a','p','b']].max().max()<1)
 x['u']=4*p*(1-p)
 x['one']=1.
 x['drop']=(a-p).clip(lower=0)
 x['return']=np.minimum(x['drop'],(b-p).clip(lower=0))
 x['abs_dp']=(b-p).abs()
 x['amove']=(a-p).abs()
 x['sign']=2*x.y-1
 for key,f in [('G',lambda z:z),('Log',np.log),('Odds',lambda z:np.log(z)-np.log1p(-z))]:
    fr=f(p)-f(a);ne=f(b)-f(p)
    x[key]=ne
    x['prev'+key]=fr
    x['risk'+key]=-x.sign*fr
    x['abs'+key]=ne.abs()
    x['mag'+key]=fr.abs()
    x['up'+key]=ne.clip(lower=0)
    x['amount'+key]=x['up'+key] if key=='G' else -np.expm1(-x['up'+key])
    x['echo'+key]=x['amount'+key]*x.u
    x['lag'+key]=fr+.25*ne
    x['lagU'+key]=fr+.25*x.u*ne
    x['riskLag'+key]=-x.sign*x['lag'+key]
    x['riskLagU'+key]=-x.sign*x['lagU'+key]
    x['riskPos'+key]=-x.sign*(fr+.25*x['amount'+key])
    x['riskPosU'+key]=-x.sign*(fr+.25*x['echo'+key])
    x['nonzero'+key]=ne.abs()*(ne.abs()>0)
    assert np.allclose(fr+ne,f(b)-f(a))
 assert np.allclose(x.amountLog,(b-p).clip(lower=0)/b)
 assert np.allclose(x.amountOdds,(b-p).clip(lower=0)/(b*(1-p)))
 return x
def read_l():
 d=read('../gold_location_20261224/labels.csv').merge(read('../gold_location_20261224/control.csv'),on='id',validate='1:1')
 assert len(d)==200
 d=scores(d);d['sL']=d.sign*d.L
 d['pbin']=np.floor(10*d.p)
 return d
def read_f():
 d=read('../delay_credit_auc_20261222/f4_scores.csv').query('mc==1').sort_values(['uid','rep','k']).copy()
 d['b']=d.groupby(['uid','rep']).post.shift(-1)
 d=d[d.b.notna()].copy()
 assert len(d)==541
 d['fam']=d.sha;d['incl']=1.;d['path']=d.uid+'_'+d.rep.astype(str)
 d['p']=d.post;d['a']=d.pre
 d=scores(d)
 assert np.allclose(d.prevOdds,d.odds,atol=1e-8)
 d['immediate']=d.after-d.before
 d['future']=d.nextF-d.prevF
 d['im_mis']=d.sign*d.immediate<0
 d['im_nonzero']=d.immediate!=0
 d['im_big']=d.immediate.abs()>=2
 d['im_gain']=d.immediate>0
 d['im_rev']=d.sign*(d.prevF-d.before)<0
 d['net_mis']=d.sign*(d.nextF-d.before)<0
 d['next_up']=d.future>0
 d['net_up']=d.nextF>d.before
 d['delayed']=(d.immediate<=0)&d.next_up&d.net_up
 assert d.next_up.eq(d.later).all() and d.delayed.eq(d.late_only).all()
 return d
pots=['G','Log','Odds']
def cols(prefix):
 return [s+t for s in prefix for t in pots]
extra=['u','b','p','k','drop','return','gate','amove','abs_dp']
activity=extra+cols(['','up','amount','echo','abs','mag','prev'])
direction=extra+cols(['','amount','echo','risk','riskLag','riskLagU','riskPos','riskPosU','prev'])
def run():
 d=read_l();f=read_f();out=[]
 for label,x in [('win',f[f.y==1]),('fail',f[f.y==0]),('pool',f)]:
    for m in ['all','path']:
        for goal in ['im_mis','im_rev','net_mis']:
            out+=auc(x,label,goal,direction,m,ref='riskG')
        for goal in ['im_big','im_nonzero','im_gain','next_up','net_up','delayed']:
            out+=auc(x,label,goal,activity+cols(['lag','lagU']),m,ref='G' if goal in ['next_up','delayed'] else 'prevG')
        out+=auc(x[x.im_nonzero],label+'_dec','im_mis',direction,m,ref='riskG')
 pd.DataFrame(out).to_csv('f4.csv',index=False)
 out=[]
 for label,t in [('win',d[d.y==1]),('fail',d[d.y==0]),('pool',d)]:
    for seg,x in [('all',t),('gate',t[t.gate_pick]),('dec',t[t.L!=0]),('strong',t[t.L.abs()>=.125]),('raw',t),('zwz2',t[t.source=='ZwZ2'])]:
        x=x.copy()
        x['mis']=x.sL<0;x['change']=x.L!=0;x['big']=x.L.abs()>=.125;x['help']=x.L>0;x['harm']=x.L<0
        for m in (['all','k','path','pbin'] if seg=='all' else ['all']):
            for goal in ['mis','change','big','help','harm']:
                out+=auc(x,label+'_'+seg,goal,direction+cols(['up','abs','mag']),m,wt=seg!='raw',ref='amountG')
    for h in ['pa','pb','ra','rb','ha','hb','relaxed']:
        for name,z in [('all',t),('gate',t[t.gate_pick])]:
            z=z.copy();z['mis']=z.sign*z[h]<0
            out+=auc(z,label+'_'+name+'_'+h,'mis',activity,ref='amountG')
 pd.DataFrame(out).to_csv('guide.csv',index=False)
if __name__=='__main__':run()
