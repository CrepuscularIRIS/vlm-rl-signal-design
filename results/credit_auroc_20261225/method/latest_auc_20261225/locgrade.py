import sys,json,gzip
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path('../gold_location_20261224').resolve()))
from panel import *
rt=C/'two_experiments/physical_pair/independent_readout_20261201/formal_v1'
sys.path[:0]=[str(rt/'code_grpo'),str(rt)]
from reward_caption import judge
import gpu as g
tok=g.Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
g.tok=tok
def load():
 x=pd.read_csv('frame.csv',float_precision='round_trip')
 x=x[x['sample']].copy();count=Counter()
 panel=json.loads(Path('../gold_location_20261224/panel.json').read_text())
 for m in ['gate_pick','s_pick','pos_pick']:
    x[m+'_latest']=x[m]
    x[m]=x[m+'_archive']
 results=[];seen=set();raw=[]
 for i,a in enumerate(panel):
    rid=a['id'];r=x[x.id==rid].iloc[0]
    assert r.uid==a['uid'] and r.k==a['k']
    p,o=[json.load(open('records/'+t+'/'+rid+'.json')) for t in ['prop','read']]
    assert p['id']==o['id']==rid and len(p['res'])==len(o['meta'])==8
    assert [t['key'] for t in p['res']]==['r']*4+['c0','c1','c2','c3']
    av=['original_image']+['observation_'+str(k+1) for k in range(r.k)]
    ys={}
    for v in o['res']:
        n=r.k+int(v['key']!='stop');avail=av+(['observation_'+str(n)] if n>r.k else [])
        z,err=g.parse(g.pref(n+1)+g.txt(v),n,avail,True)
        if z.get('kind')!='answer' or v['finish']!='stop':err.append('bad_ans')
        y=int(not err and judge('G2',z.get('answer'),r.gold))
        count['reader']+=1;count['bad_reader']+=int(bool(err))
        ys.setdefault(v['key'],[]).append(y)
        assert v['seed'] not in seen;seen.add(v['seed'])
    assert all(len(t)==4 for t in ys.values())
    klist=[];ar=[];zz=[]
    for j,(v,meta) in enumerate(zip(p['res'],o['meta'])):
        assert v['seed'] not in seen;seen.add(v['seed'])
        z,err=g.parse(g.txt(v),r.k,av)
        if v['finish']!='stop':err.append(v['finish'])
        if meta['kind']=='crop':assert not err and z['kind']=='grounding'
        if meta['kind']=='stop':assert not err and z['kind']=='answer'
        count[meta['kind']]+=1
        klist.append(meta['key'])
        ar.append(ys[meta['key']])
        zz.append(np.mean(ar[-1]) if meta['kind']!='invalid' else 0.)
        raw.append(dict(id=rid,j=j,world='real' if j<4 else 'swap',kind=meta['kind'],key=meta['key'],y=np.mean(ar[-1]),seed=v['seed']))
    assert set(klist+['stop'])==set(ys)
    a4=np.array(ar)
    gap=lambda a:np.mean(a[:4])-np.mean(a[4:])
    v=gap(a4);base=np.mean(ys['stop'])
    k_real=np.mean([key!='stop' for key in klist[:4]])
    k_swap=np.mean([key!='stop' for key in klist[4:]])
    split_a=klist[:2]+klist[4:6];split_b=klist[2:4]+klist[6:]
    results.append(dict(id=rid,L=v,Uread=base,Vreal=np.mean(a4[:4]),Vswap=np.mean(a4[4:]),J=np.mean(a4[:4])-base,
    Lbad=gap(zz),rcrop=k_real,ccrop=k_swap,allcrop=k_real==k_swap==1,pa=a4[:2].mean()-a4[4:6].mean(),pb=a4[2:4].mean()-a4[6:].mean(),
    ra=gap(a4[:,:2]),rb=gap(a4[:,2:]),ha=a4[:2,:2].mean()-a4[4:6,:2].mean(),hb=a4[2:4,2:].mean()-a4[6:,2:].mean(),
    shared=bool(set(split_a)&set(split_b)),keys=len(ys)))
 d=x.merge(pd.DataFrame(results),on='id',validate='1:1')
 assert len(d)==200 and d.fam.nunique()==37 and np.allclose(d.L,(d.pa+d.pb)/2) and np.allclose(d.L,(d.ra+d.rb)/2)
 print(count)
 d.to_csv('labels.csv',index=False);pd.DataFrame(raw).to_csv('action_grades.csv',index=False)
 Path('counts.json').write_text(json.dumps(count,indent=2))
if __name__=='__main__':load()
