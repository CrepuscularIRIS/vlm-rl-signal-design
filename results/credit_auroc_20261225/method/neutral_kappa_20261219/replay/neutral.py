import re
BODY='I will inspect this region of the image for the question.'
def rewrite(req,tok):
 # All completed assistant requests only. Image placeholders and tool responses stay byte-identical.
 think,end=tok.convert_tokens_to_ids(['<think>','</think>'])
 cache={};out=[];root=None
 for ids,g,images,k,t,limit in req:
  if k==0:root=ids
  assert ids[:len(root)]==root
  new=list(root);at=len(root)
  for i in range(k):
   a=ids.index(think,at);b=ids.index(end,a);key=tuple(ids[a:b])
   if key not in cache:
    old=tok.decode(list(key),skip_special_tokens=False)
    z=re.fullmatch(r'(<think>\s*Step \d+ \| \w+\s*\n)(.*?)(\s*)',old,re.S);assert z,old
    h=z[1]+BODY+z[3];x=tok.encode(h,add_special_tokens=False)
    assert tok.decode(x)==h
    cache[key]=x
   new+=ids[at:a]+cache[key];at=b
  new+=ids[at:]
  out.append((new,g,images,k,t,limit))
 return out

def collapse(req,rows,states):
 # The raw planner has already shared identical histories. After neutralization,
 # merge only within a question at identical tokens, grid and executed source boxes.
 from array import array
 indices={};out=[];seen={}
 for r,s in zip(rows,states,strict=True):
  if 'indices' not in r:continue
  remap=[]
  for depth,i in enumerate(r['indices']):
   ids,grid,imgs,k,target,limit=req[i]
   assert k==depth and len(imgs)==k+1
   key=(r['qid'],k,array('I',ids).tobytes(),tuple(map(tuple,grid)),tuple(map(tuple,s['env'].boxes[:k+1])),limit)
   if key not in indices:
    indices[key]=len(out);out.append(req[i])
   j=indices[key]
   assert out[j][4]==target and seen.setdefault(i,j)==j
   remap.append(j)
  r['indices']=remap
 assert len(seen)==len(req)
 return out
