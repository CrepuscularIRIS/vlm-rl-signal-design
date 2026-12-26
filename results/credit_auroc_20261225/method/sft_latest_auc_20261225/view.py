def ids_view(ids,images,grid=None,n=1):
 assert len(images)>=n>0
 keep=list(range(n))+([len(images)-1] if len(images)>n else [])
 starts=[i for i,x in enumerate(ids) if x==151652]
 ends=[i for i,x in enumerate(ids) if x==151653]
 assert len(starts)==len(ends)==len(images) and ids.count(151655)==sum(j-i-1 for i,j in zip(starts,ends))
 out=[];p=0
 for m,(i,j) in enumerate(zip(starts,ends)):
  assert p<=i<j-1 and set(ids[i+1:j])=={151655}
  out+=ids[p:i]
  if m in keep:out+=ids[i:j+1]
  p=j+1
 out+=ids[p:]
 assert out.count(151652)==len(keep) and (len(images)>n+1 or out==ids)
 return out,[images[i] for i in keep],([grid[i] for i in keep] if grid is not None else None)
def latest(st):
 h=st.copy()
 h['ids'],h['images'],h['grid']=ids_view(st['ids'],st['images'],st['grid'])
 return h
