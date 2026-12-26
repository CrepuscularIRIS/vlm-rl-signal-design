from pathlib import Path
import sys,os,re,gzip,json,hashlib
from PIL import Image
Image.MAX_IMAGE_PIXELS=400000000
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];C=ROOT/'ideaspark_run/condition-continue-credit'
G=C/'commit_retest_20261215'
sys.path.insert(0,str(G))
from heads import templates,make
S=Path('DATA_ROOT/icml/models_sft/sft_fv2beh4kch_q3vl4b')
B=Path('DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router/B51')
def read(p):return json.loads(Path(p).read_text())
def processor(path):
 from transformers import AutoProcessor
 return AutoProcessor.from_pretrained(path,local_files_only=True)
def parts(t,text):
 a=t(text,add_special_tokens=False,return_offsets_mapping=True)
 ids=a.input_ids
 assert t.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
 m=re.search(r'^<think>\s*Step\s+(\d+)\s*\|\s*(\w+)[ \t]*\n',text)
 assert m and '</think>' in text,text
 b=re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]',text)
 assert b and len(json.loads('['+b[1]+']'))==4,text
 spans=[v.span() for v in re.finditer(r'\[(?:observation_\d+|original_image)\]',text)]
 d=dict(cap=[],box=[],full=[])
 for j,(l,r) in enumerate(a.offset_mapping):
  assert not l<m.end()<r
  if l>=m.end():d['full'].append(j)
  if m.end()<=l<r<=text.index('</think>') and text[l:r].strip() and not any(l<y and r>x for x,y in spans):d['cap'].append(j)
  if b.start(1)<=l<r<=b.end(1) and text[l:r].isdigit():d['box'].append(j)
 assert all(d.values()) and ''.join(text[a.offset_mapping[j][0]:a.offset_mapping[j][1]] for j in d['box'])==re.sub(r'\D','',b[1]),text
 return ids,d
def gold(t,k,case):
 a=[i for i in make(t,k,case,{'G0':templates(k)['G0']}) if 'short' in i or 'mc' in i]
 assert len(a)==1
 return a[0]
def pix(im):return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def sig(ids,ims):
 grid=[[1,v.height//16,v.width//16] for v in ims]
 return hashlib.sha256(json.dumps(dict(ids=ids,grid=grid,pixel=list(map(pix,ims))),sort_keys=True).encode()).hexdigest()
def after(text,turn):
 r=turn['receipt']
 return text+turn['parsed']['text']+'<|im_end|>\n<|im_start|>user\n'+r['head']+'\n<|vision_start|><|image_pad|><|vision_end|>'+r['tail']+'<|im_end|>\n<|im_start|>assistant\n'
from functools import lru_cache
@lru_cache(1)
def source(path,sha):
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
 return Image.open(path).convert('RGB')
def images(r):
 im=source(r['path'],r['sha'])
 return [(im if i==0 else im.crop(r['boxes'][i-1])).resize(sz,Image.Resampling.LANCZOS) for i,sz in enumerate(r['sizes'])]
