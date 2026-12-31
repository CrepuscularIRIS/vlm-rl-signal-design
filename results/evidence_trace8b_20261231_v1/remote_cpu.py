import os,sys,ast,json,textwrap,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,'runtime/formal_v1/code_grpo')
import tput_patches as tp,easyr1_patches as ep,fw_layout
from g0 import grounding_span
from caption_env import proto
from tokenizers import Tokenizer
import torch
assert not torch.cuda.is_available()
E=Path.cwd().parent
p=Path('@EASYR1_ROOT@/verl')
def source(path,name):
    s=(p/path).read_text()
    funcs=[n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(funcs)==1
    return textwrap.dedent(''.join(s.splitlines(True)[funcs[0].lineno-1:funcs[0].end_lineno]))
dp='workers/actor/dp_actor.py'
tested=[]
def edit(cls,name,edits):
    s=source(dp if name in ('_forward_micro_batch','compute_log_prob','update_policy') else 'trainer/ray_trainer.py',name)
    for old,new in edits:
        assert s.count(old)==1,(name,old,s.count(old))
        s=s.replace(old,new)
    compile(s,'<test>','exec')
    tested.append(name)
def test_patch():
    # Run installed edit lists with imports replaced, without executing the trainer.
    from types import SimpleNamespace
    actor=SimpleNamespace()
    ep.patch_source=edit
    os.environ.update(CAPTION_SKIP_ZERO_ADV='1',CAPTION_EXACT_OLD_MASK='1',CAPTION_LOGITS_RESPONSE_ONLY='1')
    for path in ('easyr1_patches.py','tput_patches.py'):
        s=Path('runtime/formal_v1/code_grpo',path).read_text()
        f=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='install')
        ns=dict(vars(ep),easyr1_patches=ep,DataParallelPPOActor=actor,RayPPOTrainer=None,OLD=tp.OLD,NEW=tp.NEW)
        for n in f.body:
            if isinstance(n,ast.Assign) and any(getattr(q,'id','')=='actor_edits' for q in n.targets):
                if 'actor_edits' not in ns:ns['actor_edits']=ep.SEQ_EDITS+ep.ZERO_ADV_EDITS
                else:exec(ast.get_source_segment(s,n),ns)
            for call in ast.walk(n):
                if isinstance(call,ast.Call) and (getattr(call.func,'id','')=='patch_source' or getattr(call.func,'attr','')=='patch_source'):
                    eval(ast.get_source_segment(s,call),ns)
test_patch()
assert len(tested)==5,tested
tokenfile=Path('@DATA_ROOT@/myproject/evidence/Qwen3-VL-8B-SFT-GRPO-B5-20261123/sft_hf/tokenizer.json')
assert hashlib.sha256(tokenfile.read_bytes()).hexdigest()=='be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506'
tok=Tokenizer.from_file(str(tokenfile))
class T:
    def convert_ids_to_tokens(self,ids):return [tok.id_to_token(x) for x in ids]
counts=Counter()
for path in (E/'eval_gold_mc_16_20261215_v1_MC8_subset_B11/tasks').glob('*/trajectories.jsonl'):
    for a in map(json.loads,path.open()):
        for k,item in enumerate(a['turns'][:a['n_crops']]):
            ids=tok.encode(item['text'],add_special_tokens=False).ids
            parsed=proto.parse_step(item['text'].strip())
            counts['total']+=1
            try:
                span=grounding_span(T().convert_ids_to_tokens(ids),parsed,0)
                v=fw_layout.window(T(),ids,0,k+1,parsed,span)
            except (ValueError,AssertionError,KeyError,TypeError) as e:
                counts[str(e)[:80]]+=1
                continue
            assert v['caption'] and max(v['caption']) < min(v['box']+v['source'])
            assert bool(v['source'])==(k>0) and not set(v['source'])&set(v['box'])
            assert tok.decode([ids[i] for i in v['source']],skip_special_tokens=False)==(parsed['source'] if k else '')
            counts['source_tokens']+=len(v['source'])
            counts['parsed']+=1
print(json.dumps(dict(patches=tested,headers=counts)),flush=True)
assert counts['total']==3731 and counts['parsed']>.99*counts['total'],counts
