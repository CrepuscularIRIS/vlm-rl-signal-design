"""Frozen probe. Load historical code read-only. Use an isolated output directory."""
import sys,json,hashlib,os,time
from pathlib import Path
here=Path(__file__).resolve().parent
arm=sys.argv[1]
folders={'A':'eval_sc_ab_20261204T164351Z_A_step51_natural_formal_B5','B':'eval_sc_ab_20261204T164351Z_B_step51_natural_formal_B5','I':'eval_pair_credit_20261222_v1_immediate_step51_formal_B5','D':'eval_pair_credit_20261222_v1_delay_step51_formal_B5'}
source=here.parent/folders[arm]
sys.path.insert(0,str(source))
import suite,worker,present
from code_grpo import caption_env
from eval_caption_benchmark import caption_system
from present import proto
from PIL import Image
plan=json.loads((here/'panel5.json').read_text())
uids=[row['uid'] for row in plan['panel']]
assert len(set(uids))==len(uids)==104
model_id,=suite.MODELS
model=suite.MODELS[model_id]
prov=suite.read_json(source/'run_provenance.json')
assert prov['run_id']==plan['runs'][arm] and model==Path(prov['models'][model_id]['path'])
assert suite.digest(source/'worker.py').startswith('e86b7175b1ee3ca00a4f')
assert len(list(model.glob('*.safetensors')))>0
for name,size in prov['models'][model_id]['shards'].items():assert (model/name).stat().st_size==size
cases=suite.load_cases()
assert all(cases[r['uid']]['benchmark']==r['bench'] for r in plan['panel'])
assert all(Path(p).is_file() for uid in uids for p in cases[uid]['images'])
configs={'Base5':(5,8192,False,2000000),'T640':(5,640,False,2000000),'T1024':(5,1024,False,2000000),'P1M':(5,8192,False,1000000),'Replay5':(5,8192,False,2000000),'Force5':(5,8192,True,2000000)}
headroom=worker.generation_headroom
default=proto.FINAL_SUFFIX
force='\nThis is the final turn; another crop will not be executed. Answer directly using the images you have seen. Commit to your best answer. Do not abstain or output UNCLEAR.'
original=caption_env.present
def configure(name):
    n,limit,forced,px=configs[name]
    suite.BUDGETS[name]=n
    proto.MAX_CROPS=caption_env.MAX_CROPS=n
    proto.FINAL_SUFFIX=force if forced else default
    worker.generation_headroom=lambda st,length:min(limit,headroom(st,length))
    def change(image,is_original=False):
        if is_original or px==2000000:return original(image,is_original)
        old=present.AREA_MAX
        try:
            present.AREA_MAX=px
            return original(image,is_original)
        finally:present.AREA_MAX=old
    caption_env.present=change
    assert f"At most { {5:'five',11:'eleven'}.get(n,str(n)) } crops" in caption_system(n,equal_budget=True)
    for c in [1,n]:
        _,tail=proto.receipt_text(1,c,'original_image',[0,0,1,1],(100,100),(448,448),['original_image'],c,n)
        assert (tail.endswith(force if forced else default))==(c==n)
        assert f'Remaining crop calls: {n-c}.' in tail
    img=Image.new('RGB',(1568,1280))
    assert caption_env.present(img,True)[1]==original(img,True)[1]
    w,h=caption_env.present(img)[1]
    assert w*h<=px and (w*h>1000000)==(px==2000000)
# Use the same on-panel cap histories from the original full B5 for both final-turn prompts.
caps={}
for file in sorted(source.glob('tasks/*/trajectories.jsonl')):
    for r in suite.rows(file):
        if r['uid'] in uids and r['n_crops']==5:
            assert r['run_id']==prov['run_id'] and r['uid'] not in caps
            caps[r['uid']]=r
assert caps
original_class=worker.Trajectory
class Replay(original_class):
    def __init__(self,case,sample,env,budget,**kw):
        super().__init__(case,sample,env,budget,**kw)
        r=caps[case['uid']]
        for i,t in enumerate(r['turns'][:5]):
            p=proto.parse_step(t['text'])
            assert p==t['parsed']
            rec=env.step(p)
            assert rec['head']==t['receipt']['head'] and rec['tail']==t['receipt']['tail'].replace(default,proto.FINAL_SUFFIX)
            self.images.append(rec['image'])
            self.msgs.extend([dict(role='assistant',content=p['text']),dict(role='user',content=[dict(type='text',text=rec['head']+'\n'),dict(type='image'),dict(type='text',text=rec['tail'])])])
            self.turns.append(dict(t,receipt=dict(head=rec['head'],tail=rec['tail'])))
            self.gen_tokens+=t['n_tokens']
            self.prompt_tokens+=t['prompt_length']
        assert list(map(list,env.boxes[1:]))==r['boxes_abs']
        assert [list(i.size) for i in self.images]==r['presented_images']
        assert self.msgs[-1]['content'][-1]['text'].endswith(proto.FINAL_SUFFIX)
run=dict(arm=arm,source=prov['run_id'],model=str(model),configs=configs,force=force,seed=suite.SEED,temperature=suite.TEMPERATURE,top_p=suite.TOP_P,script=suite.digest(here/'scan5.py'),panel=suite.digest(here/'panel5.json'),window=24)
for name in configs:
    configure(name)
    if name in ('Replay5','Force5') and '--check' in sys.argv:
        for uid in caps: Replay(cases[uid],0,caption_env.CropEnv(cases[uid]['images'][0]),5,equal_budget=True)
print('HISTORIES',arm,len(caps),flush=True)
print('PREFLIGHT_OK',arm,model,len(uids),flush=True)
def go():
    from transformers import AutoProcessor
    from vllm import LLM
    folder=here/'formal5'/arm
    folder.mkdir(parents=True,exist_ok=True)
    suite.write_json(folder/'config.json',run)
    processor=AutoProcessor.from_pretrained(str(model),trust_remote_code=True)
    llm=LLM(model=str(model),trust_remote_code=True,dtype='bfloat16',enable_prefix_caching=True,tensor_parallel_size=1,gpu_memory_utilization=.85,max_model_len=32768,seed=suite.SEED,max_num_seqs=32,max_num_batched_tokens=16384,mm_processor_cache_gb=0,limit_mm_per_prompt={'image':18})
    for name in configs:
        configure(name)
        fixed=name in ('Replay5','Force5')
        worker.Trajectory=Replay if fixed else original_class
        task=dict(model=model_id,condition=name,name=arm+'_'+name,uids=[u for u in uids if u in caps] if fixed else uids)
        path=folder/name
        path.mkdir(exist_ok=True)
        worker.run_task(task,cases,processor,llm.llm_engine,24,path,suite.run_id(run))
        print('CELL_DONE',arm,name,(path/'summary.json').read_text().replace('\n',' '),flush=True)
if __name__=='__main__' and '--check' not in sys.argv:go()
