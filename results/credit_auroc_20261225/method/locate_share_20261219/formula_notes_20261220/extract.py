"""Export only numeric fields from one pre-existing G8. Requires the workspace ledger."""
import json, gzip
from pathlib import Path
root=Path(__file__).resolve().parent
a=[]
for x in map(json.loads,gzip.open(root/'../normalization_20261220/uncentered_step4/sample.jsonl.gz')):
    if x['step']==3 and x['qid']=='P2:mme:mme_18005':
        assert x['kind']=='G2' and not x['excluded'] and x['terminal']=='answer' and not x['delta']
        a.append(dict(index=x['i'],y=int(x['Y']),p=x['fw']['gold'],base=x['fw']['base'],z=x['fw']['z'],delta=x['fw']['actual_delta']))
assert len(a)==8 and sum(len(r['z']) for r in a)==12
(root/'example.json').write_text(json.dumps(dict(step=3,qid='P2:mme:mme_18005',rows=a),indent=2)+'\n')
