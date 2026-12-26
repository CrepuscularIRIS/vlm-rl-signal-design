from audit import *
import csv
root=Path("spot");root.mkdir(exist_ok=True)
def generate():
 rows=list(csv.DictReader(open('trajectories.csv',encoding='utf-8-sig')))
 rng=random.Random(20261219)
 selected=[]
 for m in ['A51','B51','SG51']:
  pop=[x for x in rows if x['arm']==m and int(x['dual'])]
  selected+=rng.sample(pop,10)
 rng.shuffle(selected)
 manifest=[]
 for z,a in enumerate(selected,1):
  u=a['uid'];m=a['arm'];x=D[u][m];q=Q[u];n=x['n']
  i,j,k=[int(a[c]) for c in ['second_start','second_late','second_crop']]
  if not i<=k<j:k=j-1
  view=Image.open(paths[B[u]['imgs'][0]]).convert('RGB')
  sheet=Image.new('RGB',(1020,260),'white')
  for p,s in enumerate([0,i-1,k]):
   sub=view.copy() if not s else view.crop(x['b'][s-1])
   draw(sheet,sub,(340*p,0,340,260),str(z)+'   '+('original' if s==0 else 'crop '+str(s)))
  sheet.save(root/f'{z}.jpg',quality=94)
  manifest.append(dict(no=z,uid=u,arm=m,steps=[i,j],crop=k,question=q['question'],gt=q['answer'],answer=x['a'],early=x['t'][i-1].split('<grounding>')[0],late=x['t'][j-1].split('<grounding>')[0],final=x['t'][-1],q1=a['early_quote'],q2=a['late_quote']))
 (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=='__main__':
 if len(sys.argv)==1:generate()
 else:
  n=int(sys.argv[1]);s=Image.new('RGB',(1020,260*5),'white')
  for i,x in enumerate(json.load(open(root/'manifest.json'))[n-1:n+4]):
   s.paste(Image.open(root/f"{x['no']}.jpg"),(0,260*i));print(x['no'],x['uid'],x['question'][:380],str(x['gt']),'=>',x['answer'],'\n',x['early'][:310],x['late'][:300],x['final'][:230] if x['late']!=x['final'] else '')
  s.save(root/'five.jpg',quality=92)
