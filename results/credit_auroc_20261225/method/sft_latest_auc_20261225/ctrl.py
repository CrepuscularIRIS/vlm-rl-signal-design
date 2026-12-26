from ninefeatures import *
def state1(s,q,key,p):
 w,h=q['size'];box=q[key]
 assert s.env.full.size==(w,h)
 norm=[round(x/t,9) for x,t in zip(box,[w,h,w,h])]
 text='<think>\nStep 1 | locate\nI will inspect this region for the requested detail [original_image].\n</think>\n<grounding>'+json.dumps(dict(bbox_2d=norm,source='original_image'),separators=(',',':'))+'</grounding>'
 a=proto.parse_step(text)
 t=clone(s)
 assert not proto.check_step(a,1,0,t.env.available,5)
 r=t.env.step(a)
 assert list(t.env.boxes[-1])==box and list(r['image'].size)==q['shown']
 t.images.append(r['image']);t.turns.append(dict(text=text,parsed=a))
 t.msgs.extend([dict(role='assistant',content=text),dict(role='user',content=[dict(type='text',text=r['head']+'\n'),dict(type='image'),dict(type='text',text=r['tail'])])])
 return t
@torch.inference_mode()
def measure(s,c,p,m):
 if m is None:
    _,n,keep=submit(s,p)
 else:x,n,keep=inputs(s,p)
 assert keep==[0,1]
 tok=p.tokenizer;enc=lambda t:tok.encode(t,add_special_tokens=False)
 words=[' commit',' locate',' re_examine',' fallback']
 head='<think>\nStep 2 |'
 body=head+' commit\nI will answer.\n</think>\n<answer>'
 route=[enc(head+w)[len(enc(head))] for w in words];opts=sorted(c['choices'])
 opt=[enc(w)[0] for w in opts]
 assert len(set(route))==4 and len(set(opt))==len(opt) and all(len(enc(w))==1 for w in opts)
 if m is None:return n
 ids=torch.cat([x.input_ids,torch.tensor([enc(body)],device='cuda')],1)
 z=m(input_ids=ids,attention_mask=torch.ones_like(ids),pixel_values=x.pixel_values,image_grid_thw=x.image_grid_thw,use_cache=False,logits_to_keep=len(enc(body))+1).logits[0].double()
 d=calc(x,list(make(tok,1,c,{'G0':templates(1)['G0']})),m)['G0']
 return dict(nt=n,route=z[len(enc(head))][route].tolist(),opt=z[-1][opt].tolist(),opts=opts,**d)
def run(rank):
 p=getproc();t0=time.time()
 m=None if rank<0 else loadmodel()
 for i,q in enumerate(J('control.json')):
    if rank<0 and i not in (0,40,117,373,550):continue
    if rank>=0 and i%4!=rank:continue
    path=outpath(i,'contrast')
    if path.exists():continue
    c=q['c'];s=start(c)
    assert H(Path(c['images'][0]).read_bytes())==q['sha']
    r={v:measure(state1(s,q,v,p),c,p,m) for v in ['target','miss']}
    if rank>=0:save(path,r)
    print(i,c['uid'],round(time.time()-t0,1))
if __name__=='__main__':run(int(sys.argv[1]))
