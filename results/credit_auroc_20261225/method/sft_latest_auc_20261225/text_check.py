import json,glob,re,collections
from tokenizers import Tokenizer
t=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
c=collections.Counter();bad=[];groups=0;usable=0
for f in sorted(glob.glob('records/episodes/*.json')):
 d=json.load(open(f));b=d['uid'].split(':')[0];ok=0
 for r in d['rows']:
    if r['n']:
        ids=r['turns'][0]['ids'];raw=t.decode(ids,skip_special_tokens=False)
        ca=re.search(r'Step\s+1\s*\|[^\n]*\n\s*(.*?)\s*</think>',raw,re.S)
        bb=re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]',raw)
        if bb and ca and ids==t.encode(raw,add_special_tokens=False).ids:ok+=1
        elif len(bad)<3:bad.append(raw[:300])
    if r['end']=='invalid_caption_action':
        raw=t.decode(r['turns'][-1]['ids'],skip_special_tokens=False)
        c[(b,'source' if 'reference' in raw else 'other')]+=1
 if min(r['n'] for r in d['rows'])>0 and 2<=sum(r['Y'] for r in d['rows'])<=6:groups+=1;usable+=ok==8
print(groups,usable,c,bad[:1])
