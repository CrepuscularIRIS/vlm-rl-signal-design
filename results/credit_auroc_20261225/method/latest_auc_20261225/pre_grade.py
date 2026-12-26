from locgrade import *
import glob
c=Counter()
bank={r['uid']:r for r in json.load(open('panel.json'))}
for f in glob.glob('records/expanded/*.json'):
 a=json.load(open(f));v=bank[a['uid']]
 if not v['options']:continue
 for e in a['items']:
    for side,ls in e['answers'].items():
        k=e['k']-(side=='pre')
        for z in ls:
            p,er=g.parse(z['text'].strip(),k,['original_image']+['observation_'+str(i+1) for i in range(k)])
            ok=not er and z['finish']!='length' and p.get('kind')=='answer'
            c[ok==z['valid'],int(ok and judge('G2',p.get('answer'),v['gold']))==z['Y']]+=1
print(c)
