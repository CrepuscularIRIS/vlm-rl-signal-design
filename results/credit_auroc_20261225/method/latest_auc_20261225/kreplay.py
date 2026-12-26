"""Cloud unified four-model exact-history F4/K8, no training."""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
from types import SimpleNamespace as NS
import history
D0=Path(__file__).resolve().parent
D=D0.parents[1]/'ideaspark_run/condition-continue-credit/c2c_router_stage2_20261206'
F=D.parent/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204'
sys.path.insert(0,str(F/'runtime'))
import run_oracles as R
from code_grpo.forced_answer import caption_zero_tail,prefix
from code_grpo.reward_caption import compute_score
from transformers import AutoProcessor

TURN=640;TOTAL=8192;CONTEXT=32768;BUDGET=5
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pix(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def clone(st):
 x=copy.copy(st);x.msgs=copy.deepcopy(st.msgs);x.images=list(st.images);x.turns=copy.deepcopy(st.turns)
 x.env=copy.copy(st.env);x.env.boxes=list(st.env.boxes);x.env.images=list(st.env.images);x.env.available=list(st.env.available)
 return x
def ph(st,proc):
 _,req,_,grid=R.render_fast(st,proc)
 return hashlib.sha256(json.dumps(dict(ids=req['prompt_token_ids'],grid=grid,pixel=[pix(z) for z in st.images]),sort_keys=True).encode()).hexdigest()
def score(case,txt):
 y=int(compute_score([dict(response=txt,ground_truth=dict(group='G2' if case['answer_kind']=='mcq' else 'G4',ground_truth=case['answer'],question=case['question']))])[0])
 y2=int(R.score(txt,case)['strict']['correct'])
 assert y==y2,(case['uid'],y,y2,txt)
 return y
def zero(st):
 z=clone(st);z.msgs[-1]['content'][-1]['text']=caption_zero_tail(z.msgs[-1]['content'][-1]['text'],R.proto);return z

def replay(c, keep, proc):
 assert not keep
 return R.replay(dict(case=dict(c['case'],images=[c['source']]),trajectory=c['trajectory']),proc,1,clean=False,stop=False)
