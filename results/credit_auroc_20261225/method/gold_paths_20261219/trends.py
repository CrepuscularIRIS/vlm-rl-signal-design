from paths import *
from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(20261219)
def boot(x):
 x=np.asarray(x);assert x.ndim==2
 by=[]
 for _ in range(30):by.append(x[rng.integers(len(x),size=(100,len(x)))].mean(1))
 return np.stack([x.mean(0),*np.quantile(np.vstack(by),[.025,.975],axis=0)],axis=-1)
def grade(x,h,p):
 t=x[[p+str(i) for i in range(1,6)]].values
 high=(t>=h)
 prior=x[p+'peak']>=h;end=x[p+'last']>=h
 dip=np.any((np.cumsum(high,axis=1)>0)&(t<h),axis=1)
 return np.select([end&dip,end&prior,end,prior],['recovered','kept','first_last','lost'],'never')
def tab(x,name,cols):
 v=x.groupby(cols,observed=True).agg(paths=('y','size'),families=('family','nunique'),right=('y','sum'),acc=('y','mean'),score=('rlast','mean'),before=('rprev','mean'),root=('r0','mean')).reset_index()
 v['wrong']=v.paths-v.right;v.to_csv(name+'.csv',index=False)
def describe(t,m):
 x=t[t.n>=2].copy()
 for p in ['r','m'] if m=='B16' else ['r']:
  for h in [.5,.7,.8]:
   x['shape']=grade(x,h,p)
   tab(x,f'{m}_{p}{int(h*10)}',['kind','shape'])
   if h==.7:
    x['period']=np.select([x.step<=16,x.step<=32],['01-16','17-32'],'33-51')
    tab(x,f'{m}_{p}_bytime',['kind','period','shape'])
    tab(x,f'{m}_{p}_bysource',['kind','src','shape'])
    tab(x,f'{m}_{p}_byroot',['kind',x.r0.ge(.7).rename('root_high'),'shape'])
    tab(x,f'{m}_{p}_bylength',['kind','n','shape'])
    print(m,p,pd.crosstab(x['shape'],x.y).to_dict())
 x['band']=pd.cut(x.rlast,[-1,.2,.4,.6,.8,1])
 tab(x,m+'_endcontrol',['kind','band','rmove'])
 tab(x,m+'_move',['kind','rmove'])
 x['group']=np.select([x.wins==8,x.wins==0],['right','wrong'],'mixed')
 tab(x,m+'_group',['kind','group','rmove'])
 if m=='B16':
  tab(x,'B16_2dir',['rmove','mmove'])
  tab(x,'B16_2dir_kind',['kind','rmove','mmove'])
  tab(x,'B16_2hi',['kind',x.rlast.ge(.7).rename('rh'),x.mlast.ge(.7).rename('mh')])
  x['gap']=pd.cut(x.mlast-x.rlast,[-2,-.2,.2,2]);tab(x,'B16_gap',['kind','gap'])
 else:
  x['part']=np.select([x.rmove!='up',x.rprev>=x.rpeak-x.tau,x.rlast>x.rpeak+x.tau,x.rlast<=x.r0],['no_rise','near_peak','break_peak','rebound_below_start'],'rebound_above_start')
  tab(x,'SG_rebound',['kind','part'])
  x['raised']=x.adj>0;x['positive']=x.after>0
  x.groupby(['kind','group','y','part']).agg(n=('y','size'),added=('raised','sum'),positive=('positive','sum')).to_csv('SG_actual.csv')
def pairs(t,m):
 # Success-failure average contrast within each question and realized length. Each represented question, then each family, gets equal weight.
 q=t[t.n>=2].copy()
 q['above']=1.*(q.rlast>=.7)
 feats=['rlast','rpeak','rprev','rdiff','rdrawdown','above']
 if m=='B16':
  q['neutral_gap']=q.mlast-q.rlast
  feats+=['mlast','mpeak','mprev','mdiff','mdrawdown','neutral_gap']
 rows=[]
 for typ,v in q.groupby('kind'):
  for key,z in [('all',v),('late',v[v.step>32]),('near',v)]:
   if len(z)==0:continue
   a=z[z.y==1].merge(z[z.y==0],on=['uid','family','n'],suffixes=['1','0'])
   if key=='near':a=a[(a.rlast1-a.rlast0).abs()<=.05]
   if a.empty:continue
   b=a[['uid','family','n']].copy()
   for f in feats:b[f]=a[f+'1']-a[f+'0']
   c=b.groupby(['family','uid','n'])[feats].mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
   for f,r in zip(feats,boot(c.values)):rows.append([m,typ,key,f,len(a),len(c),*r])
 pd.DataFrame(rows,columns='set kind sample feature pairs families diff lo hi'.split()).to_csv(m+'_matched.csv',index=False)
def fit(t,m):
 rows=[]
 for typ,z in t[t.n>=2].groupby('kind'):
  for stage in ['final','after2']:
   x=z.copy()
   if stage=='after2':
    x['rlast']=x.r2;x['rprev']=x['rpeak']=x.r1
    if m=='B16':x['mlast']=x.m2;x['mprev']=x['mpeak']=x.m1
   if stage=='final' and m=='SG':x['T']=x.n.astype(str)
   elif stage=='final':x['T']=x.n.astype(str)
   else:x['T']='2'
   base=pd.get_dummies(x[['src','T']],dtype=float)
   base['step']=x.step/51
   def make(fields):
    d=base.copy()
    for key in fields:
     s=x[key]
     d[key]=s
     for a in [.1,.3,.5,.7,.9]:d[key+str(a)]=(s-a).clip(lower=0)
    return d.values
   groups={'meta':[],'now':['rlast'],'history':['rlast','r0','rprev','rpeak'] if stage=='final' else ['rlast','r0','rprev'],'prior':['rpeak'],'root':['r0']}
   if m=='B16':groups.update(neutral=['mlast'],both=['mlast','rlast'],full=groups['history']+['mlast','mpeak']+(['mprev'] if stage=='final' else []))
   fold=x.family.map(lambda s:int(s,16)%5).values
   losses={};y=x.y.values
   for k,ff in groups.items():
    X=make(ff);p=np.zeros(len(x))
    for f in range(5):
     train=fold!=f
     model=LogisticRegression(C=1,max_iter=500,tol=1e-7).fit(X[train],y[train])
     p[~train]=model.predict_proba(X[~train])[:,1]
    losses[k]=(p-y)**2
   v=pd.DataFrame(losses).groupby(x.family.values).mean()
   for k,r in zip(v.columns,boot(v[['now']].values-v.values)):rows.append([m,typ,stage,k,len(x),len(v),v[k].mean(),*r])
 pd.DataFrame(rows,columns='set kind stage model paths families mse gain_over_now lo hi'.split()).to_csv(m+'_predict.csv',index=False)
if __name__=='__main__':
 for m in ['B16','SG']:
  t=pd.read_csv(m+'.csv.gz')
  describe(t,m);pairs(t,m);fit(t,m)
