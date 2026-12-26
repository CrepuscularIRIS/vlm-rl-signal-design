"""Read-only CPU replay. Run with no arguments. See REPORT.zh.md for ledger layout."""
from pathlib import Path
import json,math,sys,tarfile,hashlib
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
assert len(sys.argv)==1
sys.path.insert(0,str(D.parents[1]/'action_likelihood_20261221/retest'))
from dataset import C,G,P,opts,read
from stats import report,out
R=C/'action_gold_b0_20261221_v1/resume51/runtime/formal_v1/code_grpo'
sys.path.insert(0,str(R))
from depth_body import suffix,combine
from path_credit import normalize,trajectory

def table(name,rows):
    df=pd.DataFrame(rows)
    df.to_csv(D/(name+'.csv'),index=False)
    return df

sys.path.insert(0,str(D.parent/'stability'))
from guard import rms_control

def panel():
    tok=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
    class Adapter:
        def encode(self,x,**kw):return tok.encode(x,**kw).ids
    import pyarrow.parquet as pq
    pool=C/'gold_continue_20261214/train.parquet'
    pool_sha=hashlib.sha256(pool.read_bytes()).hexdigest()
    assert pool_sha=='b3329c00be5569dca21a6a22d9614295132ed79ac534fbe5f77c64f9bea51c06'
    poolrows=pq.read_table(pool,columns=['uid','prompt','reward_model']).to_pylist()
    targets={r['uid']:r['reward_model'] for r in poolrows}
    assert len(targets)==len(poolrows)==13000
    check=Counter()
    tok0=Adapter()
    for row in poolrows:
        src=row['uid'].split(':')[1]
        tar=row['reward_model']
        assert tar['question'] in row['prompt']
        pre,body,j=suffix(tok0,0,tar)
        y=tar['ground_truth'].strip()
        if j is None:
            assert src=='vp' and body==tok0.encode(y,add_special_tokens=False)
            check['short']+=1
            check['short_boundary_diff']+=int(tok0.encode('<answer>'+y,add_special_tokens=False)!=tok0.encode('<answer>',add_special_tokens=False)+body)
        else:
            labels={'zwz2':'ABCD','mme':'ABCDE'}[src]
            assert all(('('+a+')' if src=='mme' else a+'.') in tar['question'] for a in labels)
            assert [tok.id_to_token(b) for b in body]==['>'+a for a in labels] and labels[j]==y
            check[src]+=1
    print(pool_sha,check)
    (D/'pool.json').write_text(json.dumps(dict(pool_sha=pool_sha,counts=check),indent=2)+'\n')
    f=pd.read_csv(P/'F4.csv',float_precision='round_trip').query('mc==1').copy()
    assert len(f)==787 and (f.rise==(f.after>f.before)).all()
    states={}
    models=set()
    for path in (G/'data/rows').glob('*.json'):
        q=read(path)
        if q['uid'] not in set(f.uid):continue
        models.add(q['model'])
        opts0=q['options']
        target=targets[q['uid']]
        pre,ids,j=suffix(Adapter(),0,target)
        assert ids==q['ids'] and opts0[j]==q['gold']
        for label,id0 in zip(opts0,ids):
            assert tok.encode('<answer>'+label+'</answer>',add_special_tokens=False).tokens==['<','answer','>'+label,'</','answer','>']
        assert q['tail'][2]==ids[j]
        for r in q['records']:
            v=r['per_token']
            assert len(v)==6 and abs(sum(v)/6-r['wrap'])<1e-5
            a=opts(r['opt'],j)
            assert abs(combine(r['opt'],j)-a['g'])<1e-12
            key=q['uid'],r['rep'],r['k']
            assert key not in states
            states[key]=np.array([sum(v),v[2],a['lp'],a['g']])
    print('reader',models)
    dif=np.vstack([states[r.uid,r.rep,r.k]-states[r.uid,r.rep,r.k-1] for r in f.itertuples()])
    for i,c in enumerate(['raw','ans','opt','prob']):f[c]=dif[:,i]
    assert np.allclose(f.raw,6*f.wrap,atol=1e-5) and np.allclose(f.ans,f.vocab) and np.allclose(f.opt,f.dlog) and np.allclose(f.prob,f.dp)
    f['tags']=f.raw-f.ans
    f['log_mass']=f.ans-f.opt
    f[['uid','rep','k','bench','before','after','pre','post','raw','ans','opt','prob','tags','log_mass']].to_csv(D/'events.csv',index=False)
    summary=[]
    for left,right in [('raw','ans'),('ans','opt'),('raw','opt'),('prob','opt')]:
        x,y=f[left],f[right]
        summary.append(dict(left=left,right=right,n=len(x),opposite=int((x*y<0).sum()),left_positive_right_negative=int(((x>0)&(y<0)).sum()),left_negative_right_positive=int(((x<0)&(y>0)).sum()),either_zero=int(((x==0)|(y==0)).sum()),median_abs_gap=(x-y).abs().median(),p95_abs_gap=(x-y).abs().quantile(.95)))
    print(table('signs',summary).to_string(index=False))
    for scope,matched in [('all',None),('same_question_depth',['uid','k'])]:
        report('F4',scope,f,'rise',['prob','raw','ans','opt','tags','log_mass'],matched)
        report('F4',scope,f,'rise',['opt','raw','ans'],matched)
    for tag in ['B','S']:
        ds=pd.read_csv(P/(tag+'.csv'),float_precision='round_trip')
        for label in ['touch','cov90']:
            report(tag,'all',ds,label,['dp','dlog','vocab'])
    df=pd.DataFrame(out,columns='tag scope label signal n pos families pos_fam neg_fam pairs auc lo hi baseline diff dlo dhi valid'.split())
    df.to_csv(D/'auc.csv',index=False)
    print(df.query("baseline!='opt'")[['tag','scope','label','signal','auc','diff','dlo','dhi']].round(4).to_string(index=False))

def live():
    groups=defaultdict(list)
    counts=Counter()
    receipt=Counter()
    digest=hashlib.sha256()
    with tarfile.open(D/'ledgers.tar.gz') as ar:
        for rank in range(4):
            batch=[json.loads(line) for line in ar.extractfile('gold_rank%d.jsonl'%rank)]
            assert len(batch)==172
            for r in batch[:42*4]:
                assert r['rank']==rank and r['reader']=='rollout' and not r['swapped'] and sum(r['coverage'].values())==128
                assert r['physical']==r.get('mc',0)+r.get('short',0)+r.get('mc_fallback',0)
                for k in ['mc','mc_fallback','short','requests','logical','saved','physical','skipped']:receipt[k]+=r.get(k,0)
                receipt.update(r['coverage'])
        for line in ar.extractfile('cost_rollouts.jsonl'):
            row=json.loads(line)
            if row['step']>42:continue
            digest.update(line)
            groups[row['step'],row['uid']].append(row)
            counts[row['fw_status']]+=1
    assert len(groups)==42*256 and counts['ready']==receipt['ready'] and counts['baseline']==receipt['baseline']
    print('rank totals',receipt,'rollouts',counts)
    (D/'receipts.json').write_text(json.dumps(dict(rollouts_sha256=digest.hexdigest(),rollout_counts=counts,ranks=receipt),indent=2)+'\n')
    steps=[]
    for (step,u),rows in groups.items():
        assert len(rows)==8 and len({(r['kind'],r['qid']) for r in rows})==1
        k=rows[0]['kind']
        vals=[]
        for r in rows:
            if r['fw_status']!='ready':continue
            v=r['fw']
            rec=trajectory(v['gold'],0,0,v['log_gold'],kind=k)
            assert rec['r']==v['r']
            for t,(p,l,z,b,s) in enumerate(zip(rec['S'],rec['log_change'],v['z'],v['box_tokens'],v['source_tokens'],strict=True)):
                assert (s==0)==(t==0)
                vals.append((p,l,z,b+s,v['gold'][t],v['gold'][t+1],t+1,r['i']))
        if not vals:continue
        p,l,z,w,bef,aft,turn,idx=map(list,zip(*vals))
        assert normalize(p if k=='G2' else l)['z']==z
        if k!='G2':continue
        d=dict(step=step,qid=rows[0]['qid'],turn=turn,i=idx,pre=bef,post=aft,tokens=w,dp=p,dlog=l)
        for label,x in [('p',p),('log',l)]:
            a=normalize(x)
            d[label+'_current']=a['z']
            d[label+'_rms']=rms_control(x)
            d[label+'_center5']=np.clip((np.array(x)-a['mu'])/(a['sigma']+1e-6),-5,5) if min(x)!=max(x) else [0.]*len(x)
            d[label+'_scaled']=.3*np.clip(d[label+'_center5'],-3,3)
        steps.append(pd.DataFrame(d))
    df=pd.concat(steps,ignore_index=True)
    ex=df[(df.step==31)&df.qid.str.endswith('mme_18316')]
    assert len(ex)==6
    print(ex.round(5).to_string(index=False))
    ex.to_csv(D/'example.csv',index=False)
    rows=[]
    for scope,g in [('all',df),('first8',df[df.step<=8]),('late',df[df.step>=33]),('low_start',df[df.pre<.05]),('long_first',df[(df.turn==1)&(df.tokens>20)&df.qid.str.contains(':mme:')])]:
        for label in ['p_current','log_current','p_rms','log_rms','p_center5','log_center5','p_scaled','log_scaled']:
            x=g[label];v=x.abs()
            cap=.9 if label.endswith('scaled') else 5.
            rows.append(dict(scope=scope,variant=label,n=len(g),mean=x.mean(),abs_mean=v.mean(),p95=v.quantile(.95),at_cap=int((v>=cap-1e-12).sum()),positive_cap=int((x>=cap-1e-12).sum()),opposite_to_dp=int(((x*g.dp)<0).sum()),token_abs_sum=(v*g.tokens).sum(),token_signed_sum=(x*g.tokens).sum(),abs_share_from_low=(v*(g.pre<.05)).sum()/v.sum()))
    print(table('replay',rows).query("scope=='all'").round(4).to_string(index=False))
    summary=dict(choice_groups=len(steps),choice_turns=len(df),same_dir_cap=int(((df.p_current*df.log_current)==25).sum()),long_first_same_dir_cap=int(((df.p_current*df.log_current==25)&(df.turn==1)&(df.tokens>20)&df.qid.str.contains(':mme:')).sum()))
    (D/'totals.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':
    panel()
    live()
