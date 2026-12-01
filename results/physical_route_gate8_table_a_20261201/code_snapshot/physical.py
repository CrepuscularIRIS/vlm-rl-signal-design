"""Exact user-specified geometric classes, no changes to original scoring or training."""
import json,gzip,csv,collections
from pathlib import Path
D=Path(__file__).parent
def area(b):return (b[2]-b[0])*(b[3]-b[1])
def inter(x,y):return max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
def classify(b,f):
 if not b or not f or area(b)<=0 or area(f)<=0:return 'NA'
 i=inter(b,f);x,y=area(b),area(f)
 L=100*i>=85*x and 100*x<=70*y
 R=100*i<=30*x or (100*i>=85*y and 100*x>=140*y)
 assert not(L and R)
 return 'L' if L else 'R' if R else 'M'
def stats(v):
 c=collections.Counter()
 for x in v:
  c['pairs']+=1;c['both_delivered']+=x['both_delivered'];c['prefix_equal']+=x['prefix_equal'];c['both_valid']+=x['both_valid'];c['old_eligible']+=x['old_eligible'];c['old_nonzero']+=x['old_nonzero'];c['physical_LR']+=x['physical'];c['physical_valid']+=x['physical_valid'];c['physical_old_eligible']+=x['physical'] and x['old_eligible'];c['physical_nonzero']+=x['physical_valid'] and x['unequal'];c['physical_old_nonzero']+=x['physical'] and x['old_nonzero'];c['physical_not_old_eligible']+=x['physical_valid'] and not x['old_eligible']
  if x['physical_valid']:
   k='tie' if not x['unequal'] else 'L_win' if (x['nat_class']=='L' and x['Y_nat']==1) or (x['alt_class']=='L' and x['Y_alt']==1) else 'R_win'
   c[k]+=1
 return dict(c)
def gate():
 fn=D/'gate_pairs.jsonl.gz'
 if not fn.exists():return
 rows=[];seen=set()
 for l in gzip.open(fn,'rt'):
  r=json.loads(l);q=r['pair'];n=classify(q['nat_box'],q['first_box']);a=classify(q['alt_box'],q['first_box'])
  k=(r['step'],q['key']);assert k not in seen;seen.add(k);assert r['qid']==q['qid']
  de=bool(q['nat_second_delivered'] and q['alt_second_delivered']);pr=bool(q['prefix_sha256'] and q['prefix_sha256']==q['alt_prefix_sha256'])
  va=bool(de and pr and q['nat_terminal_valid'] and q['alt_terminal_valid'] and q['Y_nat'] in (0,1) and q['Y_alt'] in (0,1))
  old=va and not r['excluded'] and q['iou'] is not None and q['iou']<.9
  phys=de and pr and {n,a}=={'L','R'}
  uneq=va and q['Y_nat']!=q['Y_alt']
  x=dict(step=r['step'],qid=r['qid'],key=q['key'],first_box=q['first_box'],nat_box=q['nat_box'],alt_box=q['alt_box'],nat_class=n,alt_class=a,nat_behavior=q['natural_behavior'],alt_behavior=q['alternative_behavior'],nat_source=q['nat_box_source'],alt_source=q['alt_box_source'],both_delivered=de,prefix_equal=pr,both_valid=va,old_eligible=old,old_nonzero=abs(r['delta'])>1e-9,physical=phys,physical_valid=phys and va and not r['excluded'],Y_nat=q['Y_nat'],Y_alt=q['Y_alt'],unequal=uneq,delta=r['delta'],iou=q['iou'])
  assert not x['old_nonzero'] or old
  rows.append(x)
 out={'steps':sorted({x['step'] for x in rows}),'overall':stats(rows),'by_step':{str(k):stats([x for x in rows if x['step']==k]) for k in sorted({x['step'] for x in rows})},'class_pair':{'|'.join(k):v for k,v in collections.Counter((x['nat_class'],x['alt_class']) for x in rows if x['both_delivered'] and x['prefix_equal']).items()},'physical_same_source':sum(x['physical_valid'] and x['nat_source']==x['alt_source'] for x in rows),'original_eligible_same_source':sum(x['old_eligible'] and x['nat_source']==x['alt_source'] for x in rows),'prefix_issues':sum(x['both_delivered'] and not x['prefix_equal'] for x in rows)}
 (D/'gate_physical_summary.json').write_text(json.dumps(out,indent=2)+'\n')
 with (D/'gate_physical_pairs.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(out,indent=2))
def old_api():
 P=D.parent/'conditional_route_validation_20261130';pan={x['uid']:x for x in json.loads((P/'panel.json').read_text())};r=list(map(json.loads,(P/'family_results.jsonl').open()))
 rows=[]
 for x in r:
  z=dict(model=x['model'],uid=x['uid'],miss_type=x['miss_type'])
  for s in ('blur','miss'):
   f=pan[x['uid']]['views'][s][1]['box']
   for a in ('L','R','natural'):
    t=x[s+'_'+a];b=t['first_box'];z[s+'_'+a]=classify(b,f) if b is not None else 'STOP' if t['first_route']=='commit' else 'NA';z[s+'_'+a+'_Y']=t['Y']
   z[s+'_physical_pair']={z[s+'_L'],z[s+'_R']}=={'L','R'} and z[s+'_L_Y'] in (0,1) and z[s+'_R_Y'] in (0,1)
   if z[s+'_physical_pair']:
    z[s+'_D']=z[s+'_L_Y']-z[s+'_R_Y'] if z[s+'_L']=='L' else z[s+'_R_Y']-z[s+'_L_Y']
   else:z[s+'_D']=None
  rows.append(z)
 (D/'prior8_physical_replay.json').write_text(json.dumps(rows,indent=2)+'\n')
 for m in ('glm','ds'):
  a=[x for x in rows if x['model']==m];print(m,'strong physical pairs', {s:sum(x[s+'_physical_pair'] for x in a) for s in ('blur','miss')},'both',sum(x['blur_physical_pair'] and x['miss_physical_pair'] for x in a),'natural LR',sum(x['blur_natural']=='L' and x['miss_natural']=='R' for x in a))
if __name__=='__main__':gate();old_api()
