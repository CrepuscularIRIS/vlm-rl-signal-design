"""Formal full GRPO checkpoint retention, verified before pruning; no changes to training math."""
import json,os,re,shutil,time,zipfile
from pathlib import Path
MARK='RECOVERABLE.json';TRACKER='checkpoint_tracker.json'
def atomic_bytes(p,content):
 p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_bytes(content);os.replace(tmp,p)
def atomic_json(p,x):atomic_bytes(p,(json.dumps(x,indent=2,ensure_ascii=False)+'\n').encode())
def validate(folder,world):
 folder=Path(folder);a=folder/'actor'
 files=[folder/'dataloader.pt']+[a/f'{kind}_world_size_{world}_rank_{i}.pt' for i in range(world) for kind in ('model','optim','extra_state')]
 sizes={}
 for p in files:
  assert p.is_file() and p.stat().st_size>0,('missing/no data',str(p))
  with zipfile.ZipFile(p) as z:assert any(n.endswith('/data.pkl') or n=='data.pkl' for n in z.namelist()),str(p)
  sizes[str(p.relative_to(folder))]=p.stat().st_size
 assert (a/'huggingface/config.json').is_file() and (a/'huggingface/tokenizer.json').is_file()
 return sizes
def complete(root,world):
 out=[]
 for p in Path(root).glob('global_step_*'):
  m=re.fullmatch(r'global_step_(\d+)',p.name)
  if not m or not p.is_dir() or p.is_symlink() or not (p/MARK).is_file():continue
  r=json.loads((p/MARK).read_text());assert r['step']==int(m[1]) and r['world']==world and validate(p,world)==r['files'],str(p)
  out.append((int(m[1]),p))
 return sorted(out)
def rotate(root,world):
 root=Path(root).resolve();items=complete(root,world);removed=[]
 for step,p in items[:-2]:
  assert p.parent.resolve()==root and not p.is_symlink() and (p/MARK).is_file()
  shutil.rmtree(p);removed.append(step)
 return dict(removed=removed,retained=[s for s,_ in complete(root,world)])
def install(Trainer):
 if getattr(Trainer._save_checkpoint,'_cc_rolling2',False):return # private recipe retains its existing wrapper
 if getattr(Trainer._save_checkpoint,'_formal_rolling2',False):return
 raw_save=Trainer._save_checkpoint;raw_load=Trainer._load_checkpoint
 def enabled(self):
  c=self.config.trainer
  return c.save_freq==2 and c.save_limit==2 and not c.save_model_only and not self.use_critic
 def save(self):
  if not enabled(self):return raw_save(self)
  cfg=self.config.trainer;root=Path(cfg.save_checkpoint_path).resolve();world=self.actor_rollout_ref_wg.world_size
  step=int(self.global_step);folder=root/f'global_step_{step}';tracker=root/TRACKER;previous=tracker.read_bytes() if tracker.exists() else None
  assert not folder.exists(),('refusing overwrite',str(folder))
  cfg.save_limit=-1
  try:
   raw_save(self)
   rec=dict(step=step,world=world,files=validate(folder,world),verified_at=time.time(),verification='synchronized stock full save returned; archive central directory + optimizer/extra/model/dataloader checks')
   current=json.loads(tracker.read_text());assert current['last_global_step']==step and Path(current['last_actor_path']).resolve()==(folder/'actor').resolve()
   atomic_json(folder/MARK,rec)
  except BaseException:
   if previous is not None:atomic_bytes(tracker,previous)
   elif tracker.exists():tracker.unlink()
   raise
  finally:cfg.save_limit=2
  result=rotate(root,world)
  ev=Path(os.environ.get('CAPTION_CHECKPOINT_RECEIPT_DIR',str(root.parent)));ev.mkdir(parents=True,exist_ok=True)
  with (ev/'rolling_checkpoint.jsonl').open('a') as f:f.write(json.dumps(dict(step=step,save_freq=2,**result,verified_files=rec['files']))+'\n')
  print(f'[formal-rolling] step={step} complete={result["retained"]} removed={result["removed"]}',flush=True)
 def load(self):
  if not enabled(self):return raw_load(self)
  cfg=self.config.trainer;root=Path(cfg.save_checkpoint_path).resolve();world=self.actor_rollout_ref_wg.world_size
  ev=Path(os.environ.get('CAPTION_CHECKPOINT_RECEIPT_DIR',str(root.parent)));ev.mkdir(parents=True,exist_ok=True)
  policy=ev/'checkpoint_policy.json'
  if policy.exists():
   previous=json.loads(policy.read_text());assert previous['save_freq']==2 and previous['save_limit']==2 and previous['full_checkpoint']
  else:
   atomic_json(policy,dict(save_freq=2,save_limit=2,full_checkpoint=True,world=world,retention='latest two structurally verified completed checkpoints; save before prune'))
  if cfg.load_checkpoint_path is not None:
   p=Path(cfg.load_checkpoint_path).resolve();assert p.parent==root and (p/MARK).exists();validate(p,world)
  elif cfg.find_last_checkpoint and root.exists():
   items=complete(root,world)
   if items:cfg.load_checkpoint_path=str(items[-1][1])
   elif (root/TRACKER).exists():raise RuntimeError('checkpoint tracker exists but no verified complete checkpoint; explicit legacy migration required')
  raw_load(self)
 save._formal_rolling2=True;Trainer._save_checkpoint=save;Trainer._load_checkpoint=load
