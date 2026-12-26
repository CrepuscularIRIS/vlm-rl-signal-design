from nine_table import *
import sys,hashlib,collections
sys.path.insert(0,'evaluator')
from present import proto
from cls12_answers import score
from tokenizers import Tokenizer
from traj_utils import stable_seed
tok=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
def parse(text,k):
 v=proto.parse_step(text);err=proto.check_step(v,expected_step=k+1,crops_used=k,available=['original_image']+['observation_'+str(z+1)for z in range(k)],budget=5)
 return v,err
def decode(ids):return tok.decode(ids,skip_special_tokens=False).replace('<|im_end|>','').replace('<|endoftext|>','').strip()
tset=set();count=collections.Counter();errors=[];seeds=set()
for i,c in enumerate(j('nine.json')):
 r=get('episodes',i)
 assert not c['sft_image_exact']
 checked(c,r,tset)
 for row in r['rows']:
    clean=True
    for k,t in enumerate(row['turns']):
        assert t['seed']==stable_seed(20261225,c['uid'],row['rep'],k)
        text=decode(t['ids']);v,err=parse(text,k)
        count['turns']+=1
        count['old_images_removed']+=max(0,k-1)
        count['history_removed_states']+=int(k>=2)
        if err:
            clean=False
            errors.append(dict(i=i,rep=row['rep'],k=k,bench=c['benchmark'],end=row['end'],source=v.get('source'),err=err))
        if k<row['n']:assert v.get('kind')=='grounding' and not err
    ok=clean and v.get('kind')=='answer' and t['finish']!='length'
    assert ok==row['clean'] and int(ok and score(text,c)['strict']['correct'])==row['Y']
    count['Y']+=row['Y'];count['clean']+=ok;count['trace']+=1
 for f,key in [('forced',20261226),('pairs',20261228)]:
    if not Path('records',f,'431.json').exists():continue
    z=get(f,i)
    for a in z:
        k=a['k'];v,err=parse(a['txt'],k)
        assert a['seed']==stable_seed(key,c['uid'],a['rep']*4+a['j'],k)
        assert a['seed'] not in seeds
        seeds.add(a['seed'])
        assert a['txt'].startswith(f'<think>\nStep {k+1} | commit\n')
        if a['valid']:assert not err and v.get('kind')=='answer'
        assert a['y']==int(a['valid'] and score(a['txt'],c)['strict']['correct'])
        count[f]+=1;count[f+'_valid']+=a['valid']
assert tset.isdisjoint(seeds)
pd.DataFrame(errors).to_csv('errors.csv',index=False)
print(count);Path('audit_counts.json').write_text(json.dumps(count,indent=2))
