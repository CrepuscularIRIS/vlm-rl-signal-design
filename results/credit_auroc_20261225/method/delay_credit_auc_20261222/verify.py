from audit import *
def csv(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
for name in ('inputs','g8_inputs'):
 for path,digest in json.loads((D/(name+'.json')).read_text()).items():
  record(M.parent/path)
  assert inputs[path]==digest
for path in ['locate_share_20261219/delay_room/windows.csv','action_likelihood_20261221/competition_delay/turns.csv']:record(M/path)
print('inputs',len(inputs))
f=csv('f4_scores')
w=read(M/'locate_share_20261219/delay_room/windows.csv')
x=f[f.nxt.notna()&f.mc.eq(1)]
t=x.merge(w,on=['uid','rep','k'],validate='1:1')
assert len(t)==len(w)==len(x)==541 and (t.trigger==t.gate).all()
assert (t.sha==t.family).all()
assert (t.before_x==t.before_y).all() and (t.after_x==t.after_y).all()
assert (t.next_after==t.nextF).all() and (t.next_before==t.prevF).all()
assert x.late_only.sum()==73
for k in base:
 assert np.allclose((f[k]-f.s).groupby([f.uid,f.rep]).sum(),0)
for m in ['inGate','inSoft','inPositive']:
 a=roc_auc_score(x.late_only,x[m]); assert np.isclose(a,csv('selection').query('panel=="MC" and target=="strict" and method==@m').auc.item())
for col in ['raw','neutral']:
 a=csv(col+'_first').query('nxt==nxt')
 assert a.groupby('sha').uid.nunique().max()==1
 for m in base:
  scores=[roc_auc_score(u.y,u[m]) for _,u in a.groupby('sha') if u.y.nunique()==2]
  assert len(scores)==48
  assert np.isclose(np.mean(scores),csv('results').query('panel=="K8_'+col+'" and target=="two" and method==@m').auc.item())
q=pd.read_csv(D/'g8_by_item.csv.gz')
for run,v in q.query('arm=="two"').groupby('run'):
 assert len(set(v.step))==51 and not set(a.sha)&set(v.sha)
 for m in base+['Net2']:
  r=csv('g8').query('run==@run and method==@m and ref=="K0" and arm=="two" and sub=="all"').iloc[0]
  assert v.n.sum()==r.pairs and np.isclose(v.groupby('sha')[m].mean().mean(),r.auc)
for name in ['results','stress','selection','placement','g8','reliability','token']:
 z=csv(name)
 assert np.all((z.lo<=z.hi)&(z.lo>=-1)&(z.hi<=1))
 print(name,len(z))
(D/'verified_inputs.json').write_text(json.dumps(inputs,indent=2))
print('PASS')
