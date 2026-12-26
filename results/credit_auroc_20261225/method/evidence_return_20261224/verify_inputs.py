from prep import *
from replay_bank import load_rows
import collections
from transformers import AutoTokenizer
from tokenizers import Tokenizer
import gzip,sys
sys.path.insert(0,str(C/'commit_retest_20261215'))
from heads import templates,make
rec={}
for tag in ['b51','a51']:
 t=AutoTokenizer.from_pretrained(MODEL[tag],local_files_only=True)
 orig=Tokenizer.from_file(MODEL[tag]+'/tokenizer.json')
 stats=collections.Counter();mismatch=[]
 for i,a in enumerate(panel):
    c=cases[a['uid']]['case']
    opt=list(c['choices'] or {});stats['n_options_'+str(len(opt))]+=1
    for k in range(3):
        r,=[r for r in make(t,k,c,dict(G0=templates(k)['G0'])) if 'mc' in r or 'short' in r]
        assert all(v>=0 for v in r['ids'])
        if not opt:
            assert t.decode(r['ids'][r['short']:r['short']+r['length']])==str(c['answer'])
            if k==0 and r.get('segmented'):stats['segmented']+=1
    true=acts[tag][i]['real'];raw=[v for v in load_rows(tag,i) if v['side']=='real']
    assert len(raw)==len(true)==8
    for v,x in zip(raw,true):
        if not x['key'].startswith('crop:'):continue
        ids=t.encode(x['text'],add_special_tokens=False)
        assert len(ids)<700 and '<grounding>' in x['text']
        stats['crop']+=1
        stats['roundtrip_exact']+=int(t.decode(ids)==x['text'])
        stats['matches_native_tokenizer']+=int(ids==orig.encode(x['text'],add_special_tokens=False).ids)
        n=v['token_ids']
        while n and t.decode(n[-1:]) in ['<|im_end|>','<|endoftext|>']:n=n[:-1]
        stats['matches_generated_ids']+=int(ids==n)
        if ids!=n:mismatch.append(dict(i=i,j=v['k'],uid=a['uid'],decoded=t.decode(n),retokenized=x['text']))
        assert v['img_sha']==slots[i*16]['img_sha']
 print(tag,stats);rec[tag]=dict(stats,token_differences=mismatch)
files=[E/v for v in ['actions.json','bank.json','grades.json','slots.jsonl','families.csv','panel.jsonl']]+[O.parent/'delay_credit_auc_20261222/f4_scores.csv']+list((C/'pair_credit_log_20261224/raw/formal_v1_grpo').glob('*/cost_rollouts.jsonl'))
rec['inputs']={str(f.relative_to(R)):sha(f.read_bytes()) for f in files}
(O/'inputs.json').write_text(json.dumps(rec,indent=2))
