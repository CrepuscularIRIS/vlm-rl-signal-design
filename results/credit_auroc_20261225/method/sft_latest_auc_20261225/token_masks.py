import sys
from pathlib import Path
sys.path.insert(0,'evaluator')
sys.path.insert(0,'../../ideaspark_run/condition-continue-credit/action_gold_b0_20261221_v1/runtime/formal_v1/code_grpo')
from fw_layout import window
from present import proto
from tokenizers import Tokenizer
from nine_table import *
class Tok:
 tok=Tokenizer.from_file('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b/tokenizer.json')
 def convert_ids_to_tokens(self,ids):return [self.tok.id_to_token(i) for i in ids]
t=Tok()
z=[]
for i,c in enumerate(j('nine.json')):
 for r in get('episodes',i)['rows']:
    for k,o in enumerate(r['turns'][:r['n']],1):
        ids=o['ids'];parsed=proto.parse_step(t.tok.decode(ids,skip_special_tokens=True).strip())
        try:
            w=window(t,ids,0,k,parsed,(0,len(ids)))
            z.append(dict(i=i,rep=r['rep'],k=k,box=len(w['box']),source=len(w['source']),error=''))
        except ValueError as exc:z.append(dict(i=i,rep=r['rep'],k=k,error=str(exc)))
d=pd.DataFrame(z);print(d.error.value_counts());d.to_csv('token_masks.csv',index=False)
