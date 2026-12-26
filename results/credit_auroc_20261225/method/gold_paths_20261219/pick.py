import pandas as pd,json
d=pd.read_csv('B16.csv.gz');q=json.load(open('captions.json'))
p=d[(d.n>=3)&(d.kind=='G2')]
def inspect(b,n=5):
 for x in b.head(n).itertuples():
  print(x.uid,x.rep,x.y,[round(getattr(x,'r'+str(i)),2) for i in range(x.n+1)],[round(getattr(x,'m'+str(i)),2) for i in range(x.n+1)],q[f'{x.uid}/{x.rep}']['question'][:75])
inspect(p[(p.rpeak>=.7)&(p.rlast<.4)&(p.y==0)])
inspect(p[(p.mlast>.65)&(p.rlast<.5)])
inspect(p[(p.mlast<.4)&(p.rlast>.7)])
inspect(p[(p.rpeak>=.7)&(p.rlast>=.7)&(p.rdip<.25)])
