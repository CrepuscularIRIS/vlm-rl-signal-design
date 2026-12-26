from common import *
summ=[];diff=[];oof=[];split=[]
def assess(mc,pol,key,ix,yy,pr,pairs):
 n=len(yy);ids=rng.integers(0,n,(3000,n));ls={}
 c=['G2' if mc else 'G4',pol,key,n]
 for name,yhat in pr.items():
  er=(yy-yhat)**2;ls[name]=er
  cor=spearmanr(yy,yhat).statistic if np.ptp(yhat)>1e-8 and np.ptp(yy)>0 else np.nan
  summ.append([*c,name,er.mean(),np.abs(yy-yhat).mean(),cor,yy.mean(),yhat.mean()])
 for e,b in pairs:
  if e not in ls or b not in ls:continue
  d=ls[b]-ls[e]
  diff.append([*c,e,b,d.mean(),*np.quantile(d[ids].mean(1),[.025,.975])])
 z=p.loc[ix,['uid','family','fold','bench']].copy();z['target']=key;z['model']=pol;z['type']=c[0];z['label']=yy
 for name,v in pr.items():z[name]=v
 oof.append(z)
for mc in [1,0]:
 for pol in ['B','SFT','A']:
  ix=getindices(pol,mc)
  for k in ['half1','stop','natural','value']:
   if k=='half1':
    z=p.loc[ix];split.append(['G2' if mc else 'G4',pol,len(ix),np.corrcoef(z.half1,z.half2)[0,1]])
  for key in ['value','conditional','stop','natural','cost','N','gap','ngain','futureN','futureG']:
   y=p[key].values;ii=ix[np.isfinite(y[ix])]
   if not len(ii):continue
   models=['mean','src','H','L','R','G','G+H','G+L','R+H','R+G','R+G+H','src+H','policyG','policyG+H']
   if key not in ['N','gap','ngain']:models+=['N','N+H','N+L','G+N','G+N+H','R+G+N','R+G+N+H']
   pr={k:folds(ii,ii,[] if k=='mean' else [blocks[z] for z in k.split('+')],y) for k in models}
   if key in ['N','gap','ngain']:
    pr['unchanged']={'N':p.G.values,'gap':np.zeros(len(p)),'ngain':p.gain.values}[key][ii]
   if key in ['value','conditional','gap','futureN','futureG','ngain']:pr['zero']=np.zeros(len(ii))
   if pol=='B' and key in ['N','gap','value','cost']:
    for origin in ['SFT','A']:
     train=getindices(origin,mc)
     for feat in ['H','G+H','mean']:
      pr[origin+'->'+feat]=folds(train,ii,[] if feat=='mean' else [blocks[z] for z in feat.split('+')],y)
   pairs=[(e,'mean') for e in pr.keys() if e!='mean']+[('G+H','G'),('R+H','R'),('N+H','N'),('N+H','G'),('G+N','G'),('G+N+H','G+N'),('R+G+N+H','R+G+N'),('R+G+H','R+G'),('H','unchanged'),('G+H','unchanged'),('H','zero'),('src+H','src'),('policyG+H','policyG'),('G+H','G+L'),('SFT->H','SFT->mean'),('A->H','A->mean')]
   assess(mc,pol,key,ii,y[ii],pr,pairs)
 b=getindices('B',mc);a=getindices('A',mc);assert (p.family.values[a]==p.family.values[b]).all()
 for key in ['value','cost']:
  y=p[key].values.copy();y[b]-=y[a]
  deltaH=X.copy();deltaH[b]-=X[a];deltaL=L.copy();deltaL[b]-=L[a]
  g=blocks['policyG'].copy();g[b]-=g[a]
  pr={k:folds(b,b,bb,y) for k,bb in [('mean',[]),('deltaH',[deltaH]),('deltaL',[deltaL]),('deltaG',[g]),('N',[blocks['N']]),('N+deltaH',[blocks['N'],deltaH])]}
  assess(mc,'B-A',key,b,y[b],pr,[(e,'mean') for e in pr if e!='mean']+[('N+deltaH','N')])
cols=['type','model','target','n']
pd.DataFrame(summ,columns=cols+['features','mse','mae','rho','truth','pred']).to_csv('metrics.csv',index=False)
pd.DataFrame(diff,columns=cols+['features','baseline','improve','low','high']).to_csv('paired.csv',index=False)
pd.concat(oof).to_csv('predictions.csv.gz',index=False)
pd.DataFrame(split,columns=['type','model','n','half_correlation']).to_csv('reliability.csv',index=False)
p[['uid','family','readout','bench','mc','fold','R','G','N','gap','policyG','natural','stop','nc','conditional','value','cost','half1','half2','futureN','futureG']].to_csv('panel.csv',index=False)
print(len(summ),len(diff))
