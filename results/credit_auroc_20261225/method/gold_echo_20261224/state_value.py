"""B16 matched state audit. Do not use retrospectively observed b to score the decision."""
from k8 import *
sys.path.insert(0,str(D.parent.resolve()))
from behavior import behavior
sys.path.insert(0,str(Path('../action_likelihood_20261221/retest').resolve()))
from dataset import opts, changes
from scipy.special import softmax
from tokenizers import Tokenizer
fs='dp dlog trace abs_dp binary_brier margin logmargin negH top odds brier vocab wrap tv js kl'.split()
pre='p logG logOdds lowG u optionH top1 stop commit cont locate fallback reexamine abstain cont_margin delta_stop entropy actionEntropy k'.split()+fs
post='gate_pick gate pos_pick s_pick echoG G Log Odds'.split()
def inputs():
 x=read('../delay_credit_auc_20261222/f4_scores.csv').query('mc==1').copy()
 z=read_l().merge(x[['uid','rep','k','after','p_resid','p_text','gray','detail','dual_gray']],on=['uid','rep','k'],how='left',validate='1:1')
 x.k-=1
 z=z.merge(x[['uid','rep','k','before','pre','sha','y']],on=['uid','rep','k','y'],validate='1:1')
 assert len(z)==z.state.nunique()==142 and (z.fam==z.sha).all() and np.allclose(z.pre,z.p)
 assert z.groupby('fam').uid.nunique().max()==1
 tk=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
 import gzip
 ev={(v['uid'],v['rep'],v['k']):v for v in json.load(open(C/'gold_path_hypothesis_20261212/events.json'))}
 for f,v in z.groupby('file'):
    t=C/'soft_anchor_s2_independent_20261208/traces'/f
    q=json.load(open(C/'gold_condition_20261212/data/rows'/f.removesuffix('.gz')))
    assert hashlib.sha256(t.read_bytes()).hexdigest()==q['trace_sha']
    tr=json.load(gzip.open(t));gold=q['gold']
    enc=tk.encode('<answer>'+gold+'</answer>',add_special_tokens=False)
    assert q['tail']==enc.ids
    body=[i for i,(l,h) in enumerate(enc.offsets) if l<8+len(gold) and h>8]
    def opt(r):
        return dict(opts(r['opt'],q['options'].index(gold)),vocab=np.mean([r['per_token'][i] for i in body]),wrap=r['wrap'])
    for i,r in v.iterrows():
        rs={a['k']:a for a in q['records'] if a['rep']==r.rep}
        a,b=rs[r.k-1],rs[r.k]
        assert r.state==b['state'] and q['uid']==r.uid and q['sha']==r.fam
        traj=tr[r.rep]
        assert traj['rep']==r.rep
        assert hashlib.sha256(json.dumps([r.uid,traj['segments'][:2*r.k],traj['snapshot']['boxes'][1:r.k+1]]).encode()).hexdigest()==ev[r.uid,r.rep,r.k+1]['state'] and ev[r.uid,r.rep,r.k+1]['before']==r.before
        h=behavior(b['heads'],.7,r.p,a['heads'])
        cur=opt(b);ds=changes(opt(a),cur)
        assert np.isclose(ds.pop('pre'),r.a) and np.isclose(ds.pop('post'),r.p)
        vals=dict(ds,logG=cur['lp'],logOdds=cur['odds'],lowG=1-r.p,optionH=-cur['negH'],top1=cur['top'],stop=h['p_stop'],cont=h['p_continue'],cont_margin=-h['margin'],delta_stop=h['delta_stop'],entropy=h['entropy'],actionEntropy=h['action_entropy'])
        vals.update(zip(['locate','reexamine','fallback','commit','abstain'],h['p']))
        for key,val in vals.items():z.loc[i,key]=val
 assert np.allclose(z.odds,z.prevOdds) and np.allclose(z.dp,z.prevG)
 z['S']=z.before/4;z['S2']=z.after/4
 z['uidS']=z.uid+'_'+z.before.astype(str)
 z['uidK']=z.uid+'_'+z.k.astype(str)
 return z
def attach(z,dest):
 o=read(dest/'outcomes.csv.gz')
 o=o[(o['mode']=='actor')&(o.j<4)&~o.stop]
 a=o.groupby(['id','arm','j']).y.agg(['size','mean']).reset_index()
 assert a['size'].eq(4).all()
 t=a.groupby(['id','arm'])['mean'].mean().unstack()
 t['nc']=a.query("arm=='free'").groupby('id').size()
 z=z.merge(t.rename(columns={'free':'QC','force':'Q1'}),on='id',how='left',validate='1:1')
 z['gain']=z.QC-z.S;z['gain1']=z.Q1-z.S
 z['pooled']=z.QC-(z.S+z.S2)*.5
 z['placebo']=z.S2-z.S
 z.to_csv(dest/'deep_states.csv',index=False)
 return z.dropna(subset=['QC']).copy()
def run_all(x,dest):
 out=[];info=[]
 for name,v,target in [('gain',x,'gain'),('instant',x,'gain1'),('direction',x[x.gain!=0],'gain'),('open',x[x.k<4],'gain'),('full4',x[x.nc==4],'gain'),('paired',x[x.S2.notna()],'gain'),('pooled',x[x.S2.notna()],'pooled'),('placebo',x[x.S2.notna()],'placebo'),('visual',x[x.gray.notna()&x.p_text.notna()],'gain'),('success',x[x.y==1],'gain'),('fail',x[x.y==0],'gain')]:
    methods=pre+post+(['gray','detail','dual_gray','p_resid','p_text'] if name=='visual' else [])
    y=v[target]>0
    for gate,part in [('all',v),('picked',v[v.gate_pick]),('unpicked',v[~v.gate_pick])]:
        info.append(dict(group=name,pick=gate,n=len(part),families=part.fam.nunique(),pos=sum(part[target]>0),neg=sum(part[target]<0),mean=part[target].mean(),S=part.S.mean(),QC=part.QC.mean()))
    for m in ['uid','path',None,'uidS','uidK']:
        if m and m.startswith('uid') and m!='uid':
            # same family, keep the bootstrap unit at family level
            tmp=v.assign(uid=v[m]);key='uid'
        else:tmp=v;key=m
        vals=fast(tmp,y.to_numpy(),methods,key)
        for res in vals:out.append(dict(group=name,match=m or 'all',available='post' if res['score'] in post else 'pre',**res))
    if name=='gain':
        for m in ['all','fam','path']:
            for r in auc(v.assign(event=y),name,'event',methods,m,True,'p'):
                out.append(dict(group='weighted',match=m if m!='fam' else 'uid',available='post' if r['score'] in post else 'pre',**{key:r[key] for key in ['score','n','pos','pairs','auc','lo','hi','valid']},families=r['nfam']))
        for m in ['uid','path']:
            vv=[pd.DataFrame(fast(a,(a[target]>0).to_numpy(),methods,m)).set_index('score').auc for _,a in v.groupby(m) if a[target].gt(0).nunique()==2]
            for score,val in pd.concat(vv,axis=1).mean(1).items():
                out.append(dict(group='macro',match=m,available='post' if score in post else 'pre',score=score,auc=val,n=len(vv)))
 pd.DataFrame(info).to_csv(dest/'deep_counts.csv',index=False)
 d=pd.DataFrame(out);d.to_csv(dest/'deep_auc.csv',index=False)
 print(pd.DataFrame(info).iloc[:3].round(3).to_string(index=False))
 print(d.query('group=="gain" and match=="uid" and score in ["p","u","cont","commit","dp","odds","gate_pick","optionH","k"]').round(3).to_string(index=False))
if __name__=='__main__':
 dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
 run_all(attach(inputs(),dest),dest)
