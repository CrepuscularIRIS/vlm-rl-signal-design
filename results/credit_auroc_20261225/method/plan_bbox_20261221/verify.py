from pathlib import Path
from html.parser import HTMLParser
import re,subprocess
import pandas as pd
import numpy as np
O=Path(__file__).resolve().parent
t=pd.read_csv(O/'pilot.csv');v=pd.read_csv(O/'items.csv');a=pd.read_csv(O/'turn_target.csv')
# independent check via groupby-max and all refs
f=a.assign(hit=a.coverage.ge(.9))
for m,k in [('B51','B'),('K','K')]:
 g=f[f.arm==m]
 for j,field in [(1,'first'),(2,'all2'),(3,'all3'),(11,'ever')]:
  x=g[g.turn<=j].groupby(['uid','target']).hit.any().groupby(level=0).all()
  assert (x.reindex(v.uid,fill_value=False).values==v[k+field]).all()
 assert len(g.drop_duplicates(['uid','turn']))==v[k+'n'].sum()
assert (t[t.target=='Y'].Bfirst.sum(),len(t[t.target=='Y']))==(27,28)
assert t.loc[t.id==19,'coverage'].item()==1 and t.loc[t.id==35,'coverage'].item()<.4
doc=(O/'viewer.html').read_text()
assert doc.count('<article ')==doc.count('</article>')==48
paths=re.findall(r'background-image:url\((.*?)\)',doc)
assert len(paths)==96 and all((O/p).exists() for p in paths)
script=re.search(r'<script>(.*?)</script>',doc).group(1)
tags=re.findall('data-tags="([^"]+)"',doc)
subprocess.run(['node','-e',"""const cards="""+str(tags)+""".map(tags=>({dataset:{tags}})),ui={'#stage':{value:'both'},'#selection':{value:'all'},'#count':{}},document={body:{dataset:{}},querySelector:q=>ui[q],querySelectorAll:q=>q=='article'?cards:[]};"""+script+"""
for(let [s,n] of [['all',48],['miss',7],['strict',28]]){sel.value=s;update();if(cards.filter(x=>!x.hidden).length!==n)throw Error(s)}
stage.value='plan';update();if(!sel.disabled || cards.some(x=>x.hidden))throw Error('blind')
"""],check=True)
print('PASS all trajectories, 2 arms x 4 coverage horizons, 48 cases, 96 image slots and filters (node DOM stub)')
