import json,collections,csv,hashlib,sys,fcntl
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent));from physical import classify,area,inter
P=json.loads((D/'panel.json').read_text());J=json.loads((D/'jobs.json').read_text())
lock=(D/'.summary.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
compat='--compat' in sys.argv
tags=tuple(x+'_compat' for x in ('SFT4K','StandardGRPO','Qwen3-VL-4B-Instruct','Shadow','Paired8')) if compat else ('Qwen3-VL-4B-Instruct','SFT4K','StandardGRPO','Shadow','Paired8')
g=collections.defaultdict(list)
for tag in tags:
 f=D/f'{tag}.jsonl'
 log=D/f'{tag}.log'
 marker='END COMPAT '+tag.removesuffix('_compat')+' ' if compat else 'END '+tag+' 168'
 if not f.exists() or not log.exists() or not any(l.startswith(marker) for l in log.read_text().splitlines()):continue
 for r in map(json.loads,f.open()):
  assert r['model']==tag
  k=(tag,r['uid'],r['state'],r['arm']);g[k].append(r)
 for k,rs in g.items():
  if k[0]!=tag:continue
  assert [x['turn'] for x in rs]==list(range(len(rs))),k
  assert all(x['status']=='crop' for x in rs[:-1]),k
  v=P['SEU'][k[1]]['views']['B_low' if k[3]=='W_low' else 'B_high'] if k[2]=='seu' else P['atomic'][k[1]]['views'][k[2]]
  assert all(x['initial_sha']==[i['sha256'] for i in v] for x in rs),k
def terminal(k):
 a=g.get(k,[]);return a[-1] if a and a[-1]['status']!='crop' else {}
def yy(k):return terminal(k).get('Y')
def y(k):return int(yy(k)==1)
def valid(k):return yy(k) in (0,1)
def crops(k):return [r for r in g.get(k,[]) if r['status']=='crop']
def requested(k):return any(r.get('action') and ('source_view'in r['action'] or 'bbox_2d'in r['action']) for r in g.get(k,[]))
def cls(k):
 rs=g.get(k,[]);c=P['atomic'][k[1]]
 if k[2] not in ('blur','miss'):return 'NA'
 if rs and rs[0]['status']=='crop':return classify(rs[0]['actual_box'],c['views'][k[2]][1]['box'])
 if terminal(k).get('first_route')=='commit':return 'STOP'
 return 'NA'
def arm(k):
 z=terminal(k);return dict(Y=z.get('Y'),status=z.get('status','missing'),n_crops=len(crops(k)),requested=requested(k),class_phys=cls(k) if k[2] in ('blur','miss') else 'NA')
def footprint(z,sz,f):
 b=[max(z[0],f[0]),max(z[1],f[1]),min(z[2],f[2]),min(z[3],f[3])]
 if area(b)<=0 or b[2]<=b[0] or b[3]<=b[1]:return 0.
 return min((b[2]-b[0])*min(1,sz[0]/(z[2]-z[0])),(b[3]-b[1])*min(1,sz[1]/(z[3]-z[1])))
def dual_E(c,k):
 # Apply the locked per-region condition to every official region. Multi-layout remains a separate ledger.
 out=[]
 for i,f in enumerate(c['focus_boxes'],1):
  lo,hi=c['views']['blur'][i],c['views']['high'][i]
  p0=footprint(lo['box'],lo['size'],f);ph=footprint(hi['box'],hi['size'],f)
  p=max([footprint(r['actual_box'],r['render_size'],f) for r in crops(k) if inter(r['actual_box'],f)/area(f)>=.8],default=0)
  out.append(bool(p>p0 and p>=.8*ph))
 return all(out),out
def union_inside(boxes,f):
 rs=[]
 for b in boxes:
  z=[max(b[0],f[0]),max(b[1],f[1]),min(b[2],f[2]),min(b[3],f[3])]
  if z[0]<z[2] and z[1]<z[3]:rs.append(z)
 xs=sorted({x for z in rs for x in (z[0],z[2])});total=0
 for l,r in zip(xs,xs[1:]):
  ys=sorted((b[1],b[3]) for b in rs if b[0]<r and b[2]>l)
  y1=y2=0;length=0
  for lo,hi in ys:
   if lo>y2:length+=y2-y1;y1,y2=lo,hi
   else:y2=max(y2,hi)
  length+=y2-y1;total+=(r-l)*length
 return total
def frr(c,k):
 f=c['focus'];old=c['views']['miss'][1]['box'];bef=inter(f,old);aft=union_inside([old]+[r['actual_box'] for r in crops(k)],f);return (aft-bef)/(area(f)-bef)

models={};detail=[]
for tag in tags:
 expected={(tag,*x) for x in J};actual={k for k in g if k[0]==tag and terminal(k)}
 assert actual<=expected
 if len(actual)!=len(expected):models[tag]={'status':'pending_or_partial','terminal':len(actual),'expected':len(expected)};continue
 z={'status':'complete','terminal':len(actual)}
 for role in ('dual','fallback','SEU'):
  vv=[]
  for u,k in P['formal_roles'].items():
   if k!=role:continue
   c=P['atomic'].get(u);d={'model':tag,'uid':u,'role':role}
   if role=='dual':
    ld,la,hd,ha=[(tag,u,s,a) for s,a in [('blur','direct'),('blur','natural'),('high','direct'),('high','natural')]]
    e,e_parts=dual_E(c,la);L=int(bool(crops(la)));H=int(bool(crops(ha)))
    d.update(low_direct=arm(ld),low_active=arm(la),high_direct=arm(hd),high_active=arm(ha),CCD=L-H,E_geo=e,E_geo_by_layout=e_parts,n_layouts=len(c['focus_boxes']),CAS=int(L and not requested(ha) and y(la) and y(ha)),strict_CAS=int(yy(ld)==0 and L and e and y(la) and not requested(ha) and y(ha)))
   elif role=='fallback':
    md,ma,hd=[(tag,u,s,a) for s,a in [('miss','direct'),('miss','natural'),('high','direct')]];eta=frr(c,ma)
    d.update(miss_type=c['miss_type'],miss_direct=arm(md),miss_active=arm(ma),high_direct=arm(hd),kappa=eta,strict_FRR=int(eta>=.8 and y(ma)),FRR_rescue=int(yy(md)==0 and eta>=.8 and y(ma)))
   else:
    ks={a:(tag,u,'seu',a) for a in ('clean','W','K','omit_A','W_low')};d.update(arms={a:{'Y':yy(k),'A':terminal(k).get('A'),'B':terminal(k).get('B'),'status':terminal(k).get('status','missing')} for a,k in ks.items()},SEU=int(all(y(ks[a]) for a in ('clean','W','K'))))
   vv.append(d);detail.append(d)
  def totals(a):
   ar=[x[a] for x in vv];return dict(correct=sum(t['Y']==1 for t in ar),valid=sum(t['Y'] in (0,1) for t in ar),called=sum(t.get('n_crops',0)>0 for t in ar),crops=sum(t.get('n_crops',0) for t in ar))
  n=len(vv);s={'n':n}
  if role=='dual':s.update(CCD=sum(x['CCD'] for x in vv)/n,CAS=sum(x['CAS'] for x in vv),strict_CAS_all_layouts=sum(x['strict_CAS'] for x in vv),single_layout_n=sum(x['n_layouts']==1 for x in vv),strict_CAS_single_layout=sum(x['strict_CAS'] for x in vv if x['n_layouts']==1),arms={a:totals(a) for a in ('low_direct','low_active','high_direct','high_active')})
  elif role=='fallback':s.update(strict_FRR=sum(x['strict_FRR'] for x in vv),FRR_rescue=sum(x['FRR_rescue'] for x in vv),mean_kappa=sum(x['kappa'] for x in vv)/n,arms={a:totals(a) for a in ('miss_direct','miss_active','high_direct')},by_miss={k:{'n':sum(x['miss_type']==k for x in vv),'strict_FRR':sum(x['strict_FRR'] for x in vv if x['miss_type']==k)} for k in ('wrong','partial')})
  else:s.update(SEU=sum(x['SEU'] for x in vv),arms={a:{'joint':sum(x['arms'][a]['Y']==1 for x in vv),'valid':sum(x['arms'][a]['Y'] in (0,1) for x in vv),'A':sum(x['arms'][a]['A']==1 for x in vv),'B':sum(x['arms'][a]['B']==1 for x in vv)} for a in ('clean','W','K','omit_A','W_low')})
  z[role]=s
 z['valid']=sum(valid(k) for k in expected);z['terminal_status']=dict(collections.Counter(terminal(k)['status'] for k in expected));models[tag]=z
(D/('compat_summary.json' if compat else 'open_summary.json')).write_text(json.dumps(models,indent=2)+'\n');(D/('compat_family_results.jsonl' if compat else 'open_family_results.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in detail))
rows=[]
api=json.loads((D.parent/'summary.json').read_text())['models']
for m,z in [('GLM-5.4',api['glm']),('DeepSeek-v4.1-flash',api['ds'])]+list(models.items()):
 if 'dual' not in z:rows.append(dict(model=m,status=z['status'],CCD=None,CAS=None,Strict_CAS_geo=None,Strict_FRR=None,SEU=None,completion=None));continue
 if 'valid' in z:v=z['valid']
 else:v=sum(v['valid'] for k in ('dual','fallback','SEU') for v in z[k]['arms'].values())
 rows.append(dict(model=m,status='complete',CCD=z['dual']['CCD'],CAS=z['dual']['CAS']/19,Strict_CAS_geo=z['dual']['strict_CAS_all_layouts']/19,Strict_FRR=z['fallback']['strict_FRR']/19,SEU=z['SEU']['SEU']/7,completion=v/168))
with (D/('table_A_compat_sensitivity.csv' if compat else 'table_A.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(rows,indent=2))
