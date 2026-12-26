import csv,gzip,hashlib,json,collections,math
from pathlib import Path
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent
ROOT=H.parents[3]
C=ROOT/'ideaspark_run/condition-continue-credit'
panel={p['uid']:p for p in json.load(gzip.open(C/'commit_retest_20261215/panel.json.gz'))}
images=json.load(open(ROOT/'method/premise_audit_20261219/paths.json'))
pairs=list(csv.DictReader(open(H.parent/'candidate_pairs.csv')))
logs={(r['uid'],r['rep']):r for r in map(json.loads,open(C/'b_rc_training_20261206/receipts/headerfix1/step16/eval/baselines/B.jsonl')) if r['arm']=='K'}
def resize(im,area):
    scale=math.sqrt(area/(im.width*im.height))
    size=tuple(32*max(2,round(n*scale/32)) for n in im.size)
    return im.resize(size,Image.Resampling.LANCZOS)
def save(img,name):
    path='views/'+name+'.png'
    img.save(H/path,compress_level=1)
    return path
def build():
    (H/'views').mkdir(exist_ok=True)
    Image.MAX_IMAGE_PIXELS=400000000
    qs=[];calls={};pa=[]
    for j,u in enumerate(dict.fromkeys(r['uid'] for r in pairs)):
        x=panel[u];p=Path(images[x['sha']])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha']
        first=x['trajectory']['turns'][0]
        im=Image.open(p).convert('RGB')
        crop=im.crop(first['box_abs']).resize(first['image_size'],Image.Resampling.LANCZOS)
        real=resize(crop,512**2)
        blur=real.resize(tuple(max(2,round(n/16)) for n in real.size),Image.Resampling.BOX).resize(real.size,Image.Resampling.BILINEAR)
        assert blur.tobytes()!=real.tobytes()
        q=dict(uid=u,sha=x['sha'],q=x['case']['question'],kind=x['case']['answer_kind'],cap=first['parsed']['caption'],box=first['box_abs'],size=im.size,
            overview=save(resize(im,512**2),str(j)+'o'),real=save(real,str(j)+'r'),blur=save(blur,str(j)+'c'))
        qs.append(q)
        for r in [i for i in pairs if i['uid']==u]:
            assert x['sha']==r['sha']
            keys=[]
            for k in ['1','2']:
                rep=int(r['rep'+k]); name=str(j)+'_'+str(rep);keys.append(name)
                log=logs[u,rep]
                b=json.loads(r['box'+k])
                assert log['boxes'][:2]==[q['box'],b] and r['prefix']==log['prefix']
                assert 0<=b[0]<b[2]<=im.width and 0<=b[1]<b[3]<=im.height
                if name in calls:continue
                m=resize(im,384**2)
                rect=[round(z*d/n) for z,d,n in zip(b,m.size*2,im.size*2)]
                draw=ImageDraw.Draw(m)
                draw.rectangle(rect,outline='#111111',width=4)
                draw.rectangle(rect,outline='#ffff00',width=3)
                tv=log['turns'][0]
                tile=im.crop(b).resize(tv['image_size'],Image.Resampling.LANCZOS)
                calls[name]=dict(j=j,rep=rep,box=b,rect=rect,cap=tv['parsed']['caption'],marked=save(m,name+'m'),tile=save(resize(tile,512**2),name+'t'))
            pa.append([j,*keys])
    assert (len(qs),len(calls),len(pa))==(37,154,303)
    print('collapsed pairs',sum(calls[a]['rect']==calls[b]['rect'] for j,a,b in pa))
    (H/'blind.json').write_text(json.dumps(dict(qs=qs,calls=calls,pa=pa),ensure_ascii=False))
    print(len(qs),len(calls),len(pa),collections.Counter(q['kind'] for q in qs))
if __name__=='__main__':build()
