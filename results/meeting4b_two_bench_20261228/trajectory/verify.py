"""Check published counts and recompute geometric labels from the portable viewer."""
import csv, json, hashlib, collections
from pathlib import Path
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open(encoding='utf-8') as fp:return list(csv.DictReader(fp))
def digest(b,u):return hashlib.sha256((b+'|'+u).encode()).hexdigest()[:20]
def coverage(c,b):
    x,y,r,s=b
    return max(0,min(c[2],r)-max(c[0],x))*max(0,min(c[3],s)-max(c[1],y))/((r-x)*(s-y))
def mid(v):return v.replace('RelativeDelay51','RD51')
a={(x['uid'],mid(x['model'])):x for x in read('../outcomes.csv')}
w={(x['serial'],x['model']):x for x in read('../answer_audit.csv') if x['bench'] in ['aperture_zh','docgallery_tool93']}
r={(x['uid'],x['model']):x for x in read('rows.csv')}
assert a.keys()==w.keys()==r.keys() and len(r)==3852==len(read('rows.csv'))
for k,x in r.items():
    for t,v in [('sub','submitted'),('strict','strict'),('y','content'),('n','crops'),('repeat','repeat'),('bench','bench')]:
        assert x[t]==a[k][v],(k,t)
    assert x['soft']==w[k]['format_relaxed'] and x['hf']==w[k]['hit_fields'] and x['nf']==w[k]['total_fields']
    assert int(x['n'])==int(x['unique'])+int(x['repeat'])
    assert int(x['sub'])==(x['end']=='answer')
    if x['cov']:assert int(x['all80'])<=int(x['all50'])<=int(x['all25'])
html=(D/'review.html').read_text(encoding='utf8')
cases=json.JSONDecoder().raw_decode(html.split('const data=',1)[1])[0]
assert len(cases)==673
loss=set()
for u,item in cases.items():
    b='aperture_zh' if u.startswith('zf_') else 'docgallery_tool93'
    if item['tag']=='necessary' and item['B51']['hit'] and not item['RD51']['hit']:loss.add(u)
    for model in ['B51','RD51']:
        case=item[model]; x=r[digest(b,u),model]
        assert case['hit']==int(x['y']) and case['end']==x['end']
        cs=[tuple(t[1]) for t in case['steps'] if t[1]]
        assert len(cs)==case['n']==int(x['n']) and len(set(cs))==int(x['unique'])
        assert max(collections.Counter(cs).values(),default=0)==int(x['peak'])
        if not item['boxes']:
            assert u=='zf_0174' and x['cov']==''
            continue
        assert len(item['boxes'])==int(x['regions'])
        for boxes,prefix in [(cs,'cov'),(cs[-2:],'last2')]:
            best=[max((coverage(c,t)for c in boxes),default=0) for t in item['boxes']]
            assert abs(sum(o>=.5 for o in best)/len(best)-float(x[prefix]))<1e-6
            if prefix=='cov':
                for cutoff in (25,50,80):
                    assert int(x['all'+str(cutoff)])==all(o>=cutoff/100 for o in best)
            else:assert int(x['last2all'])==all(o>=.5 for o in best)
examples=read('necessary_24.csv')
assert len(examples)==len(loss)==24 and {x['题号'] for x in examples}==loss
assert sorted(collections.Counter(x['主标签']for x in examples).values())==[2,3,4,4,5,6]
p=[(r[u,'B51'],x) for (u,m),x in r.items() if m=='RD51' and x['task']=='necessary']
z=[(b,h)for b,h in p if all(t['all50']=='1' and t['sub']=='1'for t in (b,h))]
assert len(p)==243 and (len(z),sum(int(b['y'])for b,h in z),sum(int(h['y'])for b,h in z))==(212,150,137)
miss=[x for x in r.values() if x['bench']=='docgallery_tool93' and x['model']=='RD51' and x['sub']=='0']
assert (len(miss),sum(int(x['n'])for x in miss),sum(int(x['repeat'])for x in miss))==(26,1568,1093)
print('PASS: 3852 trajectories, 673 matched questions, 1346 paths, 24 reviewed cases')
