from prep import *
from multiprocessing import Pool
def item(i):
 a=panel[i];base=None;tags={}
 for t in ('a51','b51'):
    init,b,ims,lo,out,c=rows(i,t)
    img=lambda im:[im.size,sha(im.tobytes())]
    now=dict(init=init,bridge=b,ims=[img(im) for im in ims],lo=img(lo),case={k:c[k] for k in ['uid','answer','choices']},box=a['box'],sha=a['sha'],path=c['images'][0])
    if base is not None:assert base==now
    base=now
    tags[t]=[[j,raw,clean,r,img(im),key,acts[t][i]['real'][j]['box']]for j,raw,clean,r,im,key in out]
 return dict(**base,arms=tags)
if __name__=='__main__':
 with Pool(6) as p:xs=p.map(item,range(152))
 (O/'server/in.json').write_text(json.dumps(xs))
 print('ok',len(xs))
