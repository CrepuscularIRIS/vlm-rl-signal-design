from locgrade import *
for root in ['../gold_location_20261224/records','records']:
 seen=Counter();z=[]
 for a in pd.read_csv('labels.csv').itertuples():
    f=Path(root)/'prop'/(a.id+'.json')
    for j,v in enumerate(json.load(f.open())['res']):
        t=g.txt(v);p,e=g.parse(t,a.k,['original_image']+['observation_'+str(k+1) for k in range(a.k)])
        if v['finish']!='stop':e.append(v['finish'])
        if e and not seen[tuple(e)] and len(seen)<4:print(a.k,e,t[:190],t[-80:])
        seen[tuple(e)]+=1
        z.append([a.id,a.k,j,len(v['ids']),bool(e),','.join(e),v['finish'],p.get('step',''),v['seed']])
 print(root,seen.most_common(6))
 df=pd.DataFrame(z,columns='id k j length invalid err finish step seed'.split());print(df.groupby('k').invalid.agg(['mean','sum','size']));df.to_csv(('old_'if root!='records'else '')+'proposals_check.csv',index=False)
