from summarize import *
p,_=ingest(out,md);s,_=ingest(dst,'glm-5.4')
missing=[(u,m) for u in idx for m in arms if (u,m) not in p]
print(len(missing),collections.Counter(('C' if D[u][m]['y'] else 'P' if D[u][m]['end']!='answer' else 'wrong') for u,m in missing))
print(missing[:30]);print('second',len(set(k for k,(v,f) in p.items() if want(*k,v[1]))-set(s)))
