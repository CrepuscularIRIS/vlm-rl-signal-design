from confirm import *
import csv,numpy as np,pandas as pd
arms=['A51','B51','SG51']
def ingest(root,model):
 data={};usage=collections.Counter()
 for f in sorted(root.glob('*.json')):
  a=json.load(open(f));assert a['model']==model
  usage['requests']+=1;usage['input']+=a['tokens'][0];usage['output']+=a['tokens'][1]
  for k,v in a['valid'].items():
   i=tuple(a['keys'][k]);assert i not in data,i
   data[i]=(v,str(f))
 return data,dict(usage)
def families():
 par={u:u for u in D};owners={}
 def find(k):
  while k!=par[k]:par[k]=par[par[k]];k=par[k]
  return k
 for u in idx:
  for h in B[u]['imgs']:par[find(u)]=find(owners.setdefault(h,u))
 return {k:find(k) for k in D}
def make(finish=False):
 p,pr=ingest(out,md);s,sr=ingest(dst,'glm-5.4')
 checked=set(k for k,(v,f) in p.items() if want(*k,v[1]))
 print('screen',len(p),'to review',len(checked),'reviewed',len(s),'needed',len(checked-set(s)),pr,sr)
 if finish:
  assert set(p)=={(u,m) for u in idx for m in arms} and set(s)==checked
  assert len(paths)==len(wanted)==6719
  assert int((G/'sequence.exit').read_text())==0
  for n in ['SG51_B11','SG51check']:
   data=json.load(open(G/(n+'.json')))
   assert D.keys()==data.keys()
   for u,l in data.items():
    x=D[u]['SG51'];assert (l['correct'],l['crops'],l['end'])==(x['y'],x['n'],x['end'])
 fam=families()
 rows=[]
 for u in idx:
  for m in arms:
   x=D[u][m];y=x['y'];n=x['n'];end=x['end'];valid=(end=='answer' and y==0)
   (c,g,e,l,r,ok),f=p.get((u,m),(['?','0',0,0,'',False],''))
   (g2,i,j,t,q1,q2,r2,exact),f2=s.get((u,m),(['-',0,0,0,'','','',False],''))
   hit=valid and g!='0';verified=valid and exact and g2 in ('O','X','E')
   dual=hit and ok and verified and max(e,i)<min(l,j)
   post=dual and min(i,e)>=2
   rec=dict(uid=u,arm=m,family=fam[u],benchmark=Q[u]['benchmark'],kind=Q[u]['answer_kind'],sft_exact=B[u]['sft_image_exact'],
      y=y,crops=n,end=end,wrong=1-y,validwrong=int(valid),multiwrong=int(valid and n>=2),onewrong=int(valid and n==1),before2=int(valid and n<=1),
      depth='0' if not n else '1' if n==1 else '2-3' if n<=3 else '4-5' if n<=5 else '6-11',
      primary=c,screen=g,start=e,late=l,screen_reason=r,flag=int(hit),timing_ok=int(ok),screen_receipt=f,
      second=g2,second_start=i,second_late=j,second_crop=t,early_quote=q1,late_quote=q2,second_reason=r2,second_receipt=f2,quote_ok=int(verified),
      dual=int(dual),post=int(post),same_steps=int(dual and i==e and l==j),other=int(dual and g==g2=='O'),counter=int(dual and g==g2=='X'),
      original_only=int(dual and not post),replicated=int(verified and hit),miss=int(verified and not hit),negchecked=int(f2!='' and not hit),
      second_ht=int(verified)*(1 if hit else 10),all3multi=int(all(not a['y'] and a['end']=='answer' and a['n']>=2 for a in D[u].values())),ref=str(Q[u]['answer']),submitted=str(x['a']),model_run=x['run'])
   rows.append(rec)
 df=pd.DataFrame(rows)
 if finish:
  df.to_csv('trajectories.csv',index=False,encoding='utf-8-sig')
  Path('usage.json').write_text(json.dumps({'screen':pr,'review':sr,'sha_sources':len(paths),'families':len(set(fam.values()))},indent=2))
 return df
metrics=['y','wrong','crops','validwrong','onewrong','before2','multiwrong','flag','replicated','dual','post','same_steps','counter','other','negchecked','miss','second_ht']
def stats(df):
 for k in [[],['benchmark'],['depth'],['kind'],['sft_exact']]:
  g=df.groupby(['arm']+k);z=g[metrics].sum();z.insert(0,'total',g.size())
  pd.concat([z,g.primary.value_counts().unstack(fill_value=0)],axis=1).to_csv('by_'+(''.join(k) or 'arm')+'.csv')
 pd.crosstab([df.arm,df.screen],df.second).to_csv('review_transition.csv')
 cond=df[df.all3multi>0].groupby('arm')[metrics].sum();cond.to_csv('common_multi.csv')
 # family paired bootstrap, all systems use same uid and family order
 z={m:df[df.arm==m].set_index('uid').loc[idx] for m in arms}
 fnums=pd.factorize(z[arms[0]].family)[0];nf=fnums.max()+1
 specs=[];bins=[]
 def add(name,x,den):
  specs.append(name)
  bins.extend(np.bincount(fnums,weights=np.asarray(v,dtype=float),minlength=nf) for v in (x,den))
 for m,t in z.items():
  add('dual_wrong_'+m,t.dual,t.wrong)
  add('post_multi_'+m,t.post,t.multiwrong)
  add('dual_per_item_'+m,t.dual,np.ones(len(t)))
  add('ht_wrong_'+m,t.second_ht,t.wrong)
  add('same_panel_'+m,t.post*t.all3multi,t.all3multi)
  add('one_share_'+m,t.onewrong,t.wrong)
  add('micro_'+m,t.y,np.ones(len(t)))
  for bench in sorted(t.benchmark.unique()):
   mask=t.benchmark==bench;add('acc_'+bench+'_'+m,t.y*mask,mask)
 mat=np.stack(bins,axis=1);rng=np.random.default_rng(20261219)
 vals=[mat.sum(0,keepdims=True)]
 for _ in range(50):
  ids=rng.integers(nf,size=(60,nf));weights=np.stack([np.bincount(i,minlength=nf) for i in ids])
  vals.append(weights@mat)
 vals=np.vstack(vals);rat=vals[:,0::2]/vals[:,1::2];tab=dict(zip(specs,rat.T))
 for m in arms:tab['macro_'+m]=np.mean([arr for k,arr in tab.items() if k.startswith('acc_') and k.endswith('_'+m)],axis=0)
 for a,b in [('A51','B51'),('B51','SG51'),('A51','SG51')]:
  for k in ['micro','macro','dual_wrong','post_multi','dual_per_item','ht_wrong','same_panel','one_share']:
   tab[k+'_'+b+'minus'+a]=tab[k+'_'+b]-tab[k+'_'+a]
 pd.DataFrame([dict(metric=k,point=v[0],lo=np.quantile(v[1:],.025),hi=np.quantile(v[1:],.975)) for k,v in tab.items()]).to_csv('family_intervals.csv',index=False)
 x,y=z['B51'],z['SG51']
 pair=pd.DataFrame({'B_to_SG_depth':np.where(x.crops>1,'2+','01')+'→'+np.where(y.crops>1,'2+','01'),'direction':np.where(x.y>y.y,'loss',np.where(x.y<y.y,'win',np.where(x.y==1,'both right','both wrong')))},index=x.index)
 pair['SG_primary']=y.primary;pair['B_primary']=x.primary;pair['B_dual']=x.dual;pair['SG_dual']=y.dual
 pair.to_csv('paired.csv')
 print('checks passed, families',nf)
if __name__=='__main__':
 complete='finish' in sys.argv
 t=make(complete)
 print(t.groupby('arm')[metrics].sum().T)
 if complete:stats(t)
