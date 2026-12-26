"""Paired primary comparison and prespecified sensitivity checks on fixed dev152."""
from analysis_common import *
from replay_bank import tags,load_rows,L,MODEL,Tokenizer,decode,proto,cases
from panel import judge
import aggregate
from score import collect
from collections import Counter
import hashlib
from datetime import datetime
aggregate.D=D
aggregate.anchors=panel
def main():
    assert (D/'exit').read_text().strip()=='0'
    for proc in tags+['reader0','reader1']:
        assert (D/(proc+'.exit')).read_text().strip()=='0'
    wall=(datetime.fromisoformat((D/'end').read_text().strip())-datetime.fromisoformat((D/'start').read_text().strip())).total_seconds()
    assert 2*wall<10800
    g=aggregate.grades()
    bank=json.loads((D/'bank.json').read_text())
    assert set(bank)=={p.stem for p in (D/'reads').glob('*.json')}
    assert len(set(b['seed']+k for b in bank.values() for k in range(4)))==4*len(bank)
    (D/'grades.json').write_text(json.dumps(g,ensure_ascii=False))
    allr=json.loads((D/'actions.json').read_text())
    arms={};full=[];counts={}
    for tag in tags:
        rs=allr[tag]; arms[tag]=[]
        pilot=list(map(json.loads,(L/f'{tag}.replay.jsonl').open()))
        for i,(a,row) in enumerate(zip(panel,rs,strict=True)):
            row['replays']={k:dict(prefix=row['prefix'],correct=[v['y']for v in g[h]],input_sha=h)for k,h in row.pop('ids').items()}
            if i<5:assert row==pilot[i]
            m=aggregate.metrics(row,a)
            c=cases[a['uid']]['case']
            for side in ('real','control'):
                wins=0
                for x in row[side]:
                    if x['key']=='STOP':
                        p=proto.parse_step(x['text'])
                        wins+=int(judge('G2'if c['answer_kind']=='mcq'else 'G4',p['answer'],c['answer'],question=c['question']))
                m[side+'_stopwin']=wins/8
            m['gain_invalid_zero']=m['real_invalid_zero']-m['immediate']
            arms[tag].append(m)
            full.append(dict(tag=tag,uid=a['uid'],source=a['source'],pilot=int(i<5),**m))
        file=D/f'{tag}.replay.jsonl'
        file.write_text(''.join(json.dumps(row)+'\n'for row in rs))
        model,keys,values=collect(panel,file)
        assert np.array_equal(values,np.array([[x[k]for k in keys]for x in arms[tag]]))
        counts[tag]={k:sum(int(x[k]*8)for x in arms[tag]) for k in m if k.startswith(('control_','real_'))and 'zero' not in k}
        counts[tag]['flat']=sum(r['flat']for r in arms[tag])
        counts[tag]['all_crops']=sum(r['all_crops']for r in arms[tag])
        counts[tag]['positive_both']=sum(r['guidance']>0 and r['gain']>0 for r in arms[tag])
    assert all(a['immediate']==b['immediate'] for a,b in zip(*arms.values()))
    save_rows('families.csv',full)
    fields=list(arms['a51'][0])
    primary=estimate(arms,fields)
    mainfields=['guidance','gain','real','control','immediate','real_crop','control_crop']
    supp=estimate(arms,mainfields,range(5,152))
    sources=np.array([a['source'] for a in panel])
    leave=[]
    for i in list(range(len(panel)))+list(sorted(set(sources))):
        keep=np.arange(len(panel))!=i if isinstance(i,int) else sources!=i
        q={}
        for t,x in arms.items():
            mat=np.array([[r[k]for k in mainfields]for r in x])
            mu=np.mean([mat[keep&(sources==s)].mean(axis=0)for s in sorted(set(sources[keep]))],axis=0)
            q[t]=mu
        q['delta']=q['b51']-q['a51']
        leave.append(dict(omit=panel[i]['uid']if isinstance(i,int)else i,kind='family'if isinstance(i,int)else 'source',
            **{t+'_'+k:v[j] for t,v in q.items()for j,k in enumerate(mainfields)}))
    save_rows('leave_out.csv',leave)
    readerrs=Counter('|'.join(x['errors']) for h,b in bank.items() if b['i']>=5 for x in g[h]if x['errors'])
    n_new=sum(b['i']>=5 for b in bank.values())
    audit=dict(wall_seconds=wall,gpu_hours_upper_bound=2*wall/3600,new_actions=147*16*2,new_states=n_new,new_answers=4*n_new,
        reused_answers=4*(len(bank)-n_new),new_reader_errors=readerrs,counts=counts)
    (D/'results.json').write_text(json.dumps(dict(audit=audit,all=primary,new147=supp),indent=1))
    print(audit)
    for s in [primary,supp]:
        for tag,vals in s['macro'].items():print(tag,*[' '.join(f'{v*100:.2f}'for v in vals[k])for k in ['guidance','gain','real','control']])
if __name__=='__main__':main()
