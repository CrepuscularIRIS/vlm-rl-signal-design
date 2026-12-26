from pathlib import Path
import json,sys
O=Path(__file__).resolve().parent
D=O.parents[1]/'evidence_return_20261224'
p=(D/'server/prep.py').read_text()
p=p.replace('sha=lambda',"""if Path('DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router').exists():
 MODEL.update({k:'DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router/'+k.upper() for k in ['a51','b51']})
sha=lambda""")
(O/'prep.py').write_text(p)
s=(D/'server/read.py').read_text()
s=s[:s.index(' h,low=')]+''' atom='<|vision_start|><|image_pad|><|vision_end|>'
 assert bridge.count(atom)==1 and init.count(atom)==1
 clean_bridge=bridge.replace(atom,'')
 ref=old[i];assert ref['uid']==c['uid']
 oldarr={v['j']:v for v in ref['arr']}
 g0=ref['g0'];g1=ref['g1']
'''+s[s.index(' arr=[];check=None'):]
s=s.replace("z=package(req+r,[im2]);h,_=go(z,s1","z=package(clean_bridge+req+r,[im2]);h,_=go(z,s0").replace("values['ll']=ll(h,raw);values['low']=lp[j]","assert oldarr[j]['key']==key;values['ll']=oldarr[j]['ll'];values['low']=oldarr[j]['low']").replace('init+bridge+req+r,im+[im2]','init+clean_bridge+req+r,[im[0],im2]').replace('s1[','s0[').replace("start=time.monotonic()","old={x['i']:x for x in map(json.loads,(O/('old_'+tag+'.jsonl')).open())}\nstart=time.monotonic()")
(O/'read.py').write_text(s)
for tag in ['a51','b51','ia51','ib51','da51','db51']:
 (O/('old_'+tag+'.jsonl')).write_bytes((D/(('server/' if len(tag)==4 else '')+tag+'.jsonl')).read_bytes())
