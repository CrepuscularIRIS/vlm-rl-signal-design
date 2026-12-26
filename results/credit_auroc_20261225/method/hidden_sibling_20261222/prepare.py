import json,os,hashlib,collections
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import g0,caption_env as env,fw_layout
from reward_caption import compute_score
pool={x['uid']:x for x in pq.read_table('SCRATCH_ROOT/datasets/rl_pool_v2_c5_20261112/train.parquet').to_pylist()}
t=AutoTokenizer.from_pretrained(os.environ['model'])
grp={(g['step'],g['q']):g for g in map(json.loads,open('../visual_sibling_20261222/panel.jsonl')) if g['panel']=='sg' and min(g['y'])>=0}
assert len(grp)==787
stats=collections.Counter()
selected=[]
for rank in range(4):
 lines=(Path(os.environ['q'])/f'resume51/train_trace/rank{rank}.jsonl').read_text().splitlines()
 for j in range(0,4096,8):
    step=j//512+9;uid=json.loads(lines[j])['qid']
    if (step,uid) not in grp:continue
    g=grp.pop((step,uid)); rows=[]
    a=pool[uid]
    assert a['images'][0]==g['path'] and hashlib.sha256(Path(g['path']).read_bytes()).hexdigest()==g['fam']
    for i,s in enumerate(lines[j:j+8]):
        x=json.loads(s);seg=x['segments']
        assert x['qid']==uid and i==x['sample_index'] and x['delivered_boxes_abs'][1]==g['box'][i] and seg[0]['policy'] and not seg[1]['policy']
        full=[k for z in seg if z['policy'] for k in z['token_ids']]
        assert int(compute_score([dict(response=t.decode(full,skip_special_tokens=True).strip(),ground_truth=a['reward_model'])])[0])==g['y'][i]
        req=seg[0]['token_ids'];rec=seg[1]['token_ids'];text=t.decode(req,skip_special_tokens=True).strip()
        pq1=env.proto.parse_step(text)
        try:
            sp=g0.grounding_span(t.convert_ids_to_tokens(req),pq1,0)
            f=fw_layout.window(t,req,0,1,pq1,sp)
        except (ValueError,AssertionError,KeyError,TypeError) as e:
            stats['excluded_'+str(e)[:60]]+=1;break
        assert f['caption'] and f['box'] and max(f['caption'])<min(f['box'])
        rows.append(dict(req=req,rec=rec,c=f['caption'],b=f['box']))
    if len(rows)==8:
        stats[str(step)]+=1;selected.append(dict(g,rows=rows,head=a['env_head'],tail=a['env_tail']))
assert not grp
selected.sort(key=lambda g:(g['step'],g['q']))
for rank in range(4):
 with open(f'panel{rank}.jsonl','w') as out:
    for r in selected[rank::4]:print(json.dumps(r),file=out)
print(json.dumps(stats))
