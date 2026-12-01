"""Batch same frozen 45-family API tool protocol, no training."""
import json,hashlib,io,os,argparse
from pathlib import Path
from PIL import Image
from score_frozen import SYS,SS,INSTR,field,score,val
D=Path(__file__).resolve().parent;P=json.loads((D/'panel.json').read_text());J=json.loads((D/'jobs.json').read_text());C=json.loads((D/'contract.json').read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def contains(a,b):return a[0]<=b[0] and a[1]<=b[1] and a[2]>=b[2] and a[3]>=b[3]
def tb(t):return {'type':'text','text':t}
def ib(v):
 raw=(D/v['file']).read_bytes();assert sha(raw)==v['sha256'];return {'type':'image','image':Image.open(io.BytesIO(raw)).convert('RGB')}
def start(u,s,a):
 if s=='seu':
  c=P['SEU'][u];q=f'What are the values of A ({field(c["A"])}) and B ({field(c["B"])})? Return the two fields in the specified format.'
  note=''
  if a!='omit_A':
   note=f'Previous notes:\nA: {c["A"]["field"]} = {c["A"]["gold"]}.'
   if a in ('W','K','W_low'):note+=f'\nB: {c["B"]["field"]} = {c["B"]["gold"] if a=="K" else c["wrong_B"]}.'
  vs=c['views']['B_low' if a=='W_low' else 'B_high']
  content=[tb(q)]+([tb(note)] if note else [])+[tb('Current image:')]+[ib(v) for v in vs]
  return dict(uid=u,state=s,arm=a,c=c,content=content,initial_sha=[v['sha256'] for v in vs],budget=0,turn=0,sys=SS,views=[])
 c=P['atomic'][u];vs=c['views'][s];boxes={0:vs[0]['box']};content=[tb(c['question'])];led=[]
 for i,v in enumerate(vs,1):
  boxes[i]=v['box'];name='full-image overview' if i==1 else 'already delivered first crop' if len(vs)==2 else 'already delivered evidence crop'
  content.extend([tb(f'View {i} ({name}). Coordinates for this view are normalized from 0 to 1000.'),ib(v)])
  led.append(dict(id=i,box=v['box'],size=v['size'],sha256=v['sha256']))
 w,h=boxes[0][2:]
 for i in range(2,len(vs)+1):
  f=boxes[i];z=[round(1000*f[0]/w),round(1000*f[1]/h),round(1000*f[2]/w),round(1000*f[3]/h)]
  q=f'View 2 occupies {z} in the 0–1000 coordinate system of the full image (View 0 or View 1). If you use View 2 itself as source, its own entire range is [0,0,1000,1000].' if len(vs)==2 else f'View {i} occupies {z} on the 0–1000 coordinate system of the full image (View 0 or View 1). Its own range is [0,0,1000,1000].'
  content.append(tb(q))
 return dict(uid=u,state=s,arm=a,c=c,content=content,initial_sha=[v['sha256'] for v in vs],budget=0 if a=='direct' else 2,turn=0,sys=SYS,views=led,boxes=boxes,first_route=None,first_geometry=None)
def payload(j):
 if j['state']=='seu':return j['content']
 return j['content']+[tb(f'Remaining new crop calls: {j["budget"]}. '+INSTR['natural' if j['budget'] else 'direct'])]
def parse(text,finish):
 if finish in ('length','max_tokens'):return None,'output_limit'
 s=text.strip();f=chr(96)*3
 if s.startswith(f):s=s.removeprefix(f+'json').removeprefix(f).removesuffix(f).strip()
 try:a=json.loads(s)
 except ValueError:return None,'invalid_json'
 return (a,'ok') if isinstance(a,dict) else (None,'invalid_json')
def crop(j,a):
 if set(a)!={'source_view','bbox_2d'}:raise ValueError('schema')
 s=a['source_view'];v=a['bbox_2d']
 if type(s)is not int or s not in j['boxes']:raise ValueError('source')
 if not isinstance(v,list) or len(v)!=4 or any(type(t)is not int or not 0<=t<=1000 for t in v):raise ValueError('bbox')
 x,y,u,w=v
 if x>=u or y>=w:raise ValueError('bbox_order')
 A,B,C,E=j['boxes'][s];X=C-A;Y=E-B
 b=[A+X*x//1000,B+Y*y//1000,A+(X*u+999)//1000,B+(Y*w+999)//1000]
 if area(b)<=0:raise ValueError('empty')
 with Image.open(D/j['c']['source_image']) as raw:
  im=raw.convert('RGB').crop(b);im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
 buf=io.BytesIO();im.save(buf,format='PNG');return b,im,sha(buf.getvalue())
def process(j,raw,finish,tokens,model):
 a,status=parse(raw,finish);r=dict(model=model,uid=j['uid'],state=j['state'],arm=j['arm'],turn=j['turn'],remaining=j['budget'],initial_sha=j['initial_sha'],views=j['views'].copy(),raw=raw,finish_reason=finish,gen_tokens=tokens,status=status)
 if j['state']=='seu':
  av=bv=None
  if status=='ok':
   if set(a)=={'A','B'}:av=val(a['A'],j['c']['A']);bv=val(a['B'],j['c']['B'])
   r['status']='answer' if av is not None and bv is not None else 'invalid_answer'
  r.update(A=av,B=bv,Y=int(av==bv==1) if av is not None and bv is not None else None);return r
 if status=='ok':
  r['action']=a
  if set(a)=={'answer'}:
   r['Y'],r['status']=score(json.dumps(a,ensure_ascii=False),finish,dict(j['c'],gold_atomic=j['c']['gold']))
   if j['turn']==0:j['first_route']='commit'
  elif 'source_view'in a or 'bbox_2d'in a:
   if not j['budget']:r.update(status='invalid_action',error='budget')
   else:
    try:b,im,h=crop(j,a)
    except ValueError as e:r.update(status='invalid_action',error=str(e))
    else:
     k=max(j['boxes'])+1;j['boxes'][k]=b;j['budget']-=1;f=j['boxes'][2]
     if j['turn']==0:
      j['first_route']='L' if contains(f,b) else 'R'
      j['first_geometry']='equal' if b==f else 'nested' if contains(f,b) else 'disjoint' if inter(f,b)==0 else 'contains_prior' if contains(b,f) else 'overlap_outside'
     r.update(status='crop',actual_box=b,render_size=list(im.size),crop_sha=h,source_view=a['source_view'],focus_iog=inter(b,j['c']['focus'])/area(j['c']['focus']))
     j['views'].append(dict(id=k,box=b,size=list(im.size),sha256=h))
     j['content'].extend([tb(f'Result: executed crop from View {a["source_view"]}. New View {k}; normalized coordinates 0 to 1000 relative to that view.'),{'type':'image','image':im}])
  else:r['status']='invalid_action'
 r.update(first_route=j['first_route'],first_geometry=j['first_geometry']);j['turn']+=1
 return r
def test():
 assert sha((D/'panel.json').read_bytes())==C['bundle_panel_sha'] and len(J)==168
 for u,s,a in J:
  j=start(u,s,a);assert j['initial_sha']
  if a=='natural':
   b,im,h=crop(j,{'source_view':2,'bbox_2d':[0,0,1000,1000]});assert b==j['boxes'][2] and im.width>0
 print('CPU all 168 jobs and crop renderer passed',flush=True)
def main():
 q=argparse.ArgumentParser();q.add_argument('--checkpoint');q.add_argument('--tag');q.add_argument('--cpu-test',action='store_true');q.add_argument('--max-seqs',type=int,default=4);q.add_argument('--gpu-util',type=float,default=.82);q.add_argument('--allow-gpu0',action='store_true');z=q.parse_args()
 if z.cpu_test:test();return
 assert os.environ.get('CUDA_VISIBLE_DEVICES') in ('1','2','3') or (z.allow_gpu0 and os.environ.get('CUDA_VISIBLE_DEVICES')=='0')
 from transformers import AutoProcessor
 from vllm import LLM,SamplingParams
 out=D/f'{z.tag}.jsonl';assert not out.exists()
 proc=AutoProcessor.from_pretrained(z.checkpoint,local_files_only=True)
 e=LLM(model=z.checkpoint,tensor_parallel_size=1,dtype='bfloat16',max_model_len=24576,max_num_seqs=z.max_seqs,limit_mm_per_prompt={'image':8},gpu_memory_utilization=z.gpu_util,enforce_eager=True,trust_remote_code=False)
 p=SamplingParams(temperature=0,max_tokens=4096);count=0
 for i in range(0,len(J),z.max_seqs):
  jobs=[start(*x) for x in J[i:i+z.max_seqs]]
  while jobs:
   req=[]
   for j in jobs:
    c=payload(j);prompt=proc.apply_chat_template([{'role':'system','content':j['sys']},{'role':'user','content':c}],tokenize=False,add_generation_prompt=True);imgs=[x['image'] for x in c if x['type']=='image'];req.append({'prompt':prompt,'multi_modal_data':{'image':imgs}})
   outputs=e.generate(req,p,use_tqdm=False);nextjobs=[]
   with out.open('a') as f:
    for j,o in zip(jobs,outputs,strict=True):
     v=o.outputs[0];r=process(j,v.text,v.finish_reason,len(v.token_ids),z.tag);f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
     if r['status']=='crop':nextjobs.append(j)
     else:count+=1;print('DONE',z.tag,j['uid'],j['state'],j['arm'],r['status'],r.get('Y'),flush=True)
   jobs=nextjobs
 assert count==len(J);print('END',z.tag,count,flush=True)
if __name__=='__main__':main()
