"""Independent exact geometry replay and boundary-sensitivity audit; no training changes."""
from pathlib import Path
import gzip,json,collections,csv,math
from fractions import Fraction as F
D=Path(__file__).parent;P=D.parent
def area(b):
 assert len(b)==4 and all(isinstance(x,(int,float)) for x in b) and b[0]<b[2] and b[1]<b[3],b
 return F(b[2]-b[0])*F(b[3]-b[1])
def inter(a,b):return F(max(0,min(a[2],b[2])-max(a[0],b[0])))*F(max(0,min(a[3],b[3])-max(a[1],b[1])))
def ratios(b,f):
 i=inter(b,f);x,y=area(b),area(f);return (i/x,i/y,x/y)
def classify(z):
 u,v,r=z;L=u>=F(85,100) and r<=F(70,100);R=u<=F(30,100) or (v>=F(85,100) and r>=F(140,100));assert not (L and R);return 'L' if L else 'R' if R else 'M'
def distances(z):
 u,v,r=z;zero=F(0)
 return max(zero,F(85,100)-u,r-F(70,100)),min(max(zero,u-F(30,100)),max(zero,F(85,100)-v,F(140,100)-r))
def quant(x,p):
 if not x:return None
 x=sorted(x);i=(len(x)-1)*p;a=int(i);return float(x[a]+(x[min(a+1,len(x)-1)]-x[a])*(i-a))
def audit(fn,label):
 a=[];c=collections.Counter();errors=[]
 for l in gzip.open(fn,'rt'):
  v=json.loads(l);q=v['pair']
  ok=q['nat_second_delivered'] and q['alt_second_delivered'] and q['prefix_sha256'] and q['prefix_sha256']==q['alt_prefix_sha256'] and q['nat_terminal_valid'] and q['alt_terminal_valid'] and q['Y_nat'] in (0,1) and q['Y_alt'] in (0,1) and not v['excluded']
  if not ok:continue
  nat,alt,f=q['nat_box'],q['alt_box'],q['first_box']
  if not all((nat,alt,f)):errors.append((v['step'],q['key'],'missing_box'));continue
  n,b=ratios(nat,f),ratios(alt,f);i=inter(nat,alt);iou=float(i/(area(nat)+area(alt)-i))
  if abs(iou-q['iou'])>1e-8:errors.append((v['step'],q['key'],'iou_mismatch',iou,q['iou']))
  if q['iou']>=.9:continue
  x,y=classify(n),classify(b);nl,nr=distances(n);al,ar=distances(b);margin=min(max(nl,ar),max(nr,al));phys={x,y}=={'L','R'}
  assert phys==(margin==0)
  reason='valid_LR' if phys else 'same_confident_class' if x==y and x!='M' else 'both_M' if x==y=='M' else 'one_M'
  d={'step':v['step'],'qid':v['qid'],'key':q['key'],'nat_class':x,'alt_class':y,'reason':reason,'nat_u':float(n[0]),'nat_v':float(n[1]),'nat_area_ratio':float(n[2]),'alt_u':float(b[0]),'alt_v':float(b[1]),'alt_area_ratio':float(b[2]),'min_pair_relaxation':float(margin),'nonzero':abs(v['delta'])>1e-9,'same_source':q['nat_box_source']==q['alt_box_source'],'nat_behavior':q['natural_behavior'],'alt_behavior':q['alternative_behavior'],'iou':iou,'Y_nat':q['Y_nat'],'Y_alt':q['Y_alt']}
  a.append(d)
 assert not errors,errors[:10]
 out={'scope':label,'eligible':len(a),'reason':dict(collections.Counter(x['reason'] for x in a)),'class_pairs':dict(collections.Counter(x['nat_class']+'|'+x['alt_class'] for x in a)),'nonzero_by_reason':dict(collections.Counter(x['reason'] for x in a if x['nonzero'])),'same_source_by_reason':dict(collections.Counter(x['reason'] for x in a if x['same_source'])),'sensitivity':{}}
 for t in ('same_confident_class','one_M','both_M','ALL_nonLR'):
  v=[x for x in a if (x['reason']==t or (t=='ALL_nonLR' and x['reason']!='valid_LR'))];z=[x['min_pair_relaxation'] for x in v]
  out['sensitivity'][t]={'n':len(z),'margin_quantile_10_25_50_75_90':[quant(z,p) for p in (.1,.25,.5,.75,.9)],'relax_le_0.02':sum(x<=.02+1e-12 for x in z),'relax_le_0.05':sum(x<=.05+1e-12 for x in z),'relax_le_0.10':sum(x<=.1+1e-12 for x in z),'relax_le_0.20':sum(x<=.2+1e-12 for x in z)}
 out['by_step']={str(s):dict(collections.Counter(x['reason'] for x in a if x['step']==s)) for s in sorted({x['step'] for x in a})}
 with (D/f'{label}_geometry_margin.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
 return out
if __name__=='__main__':
 r={'step1_6':audit(D/'gate_pairs_step1_6_snapshot.jsonl.gz','step1_6'),'latest':audit(P/'gate_pairs.jsonl.gz','latest')};(D/'decomposition.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
