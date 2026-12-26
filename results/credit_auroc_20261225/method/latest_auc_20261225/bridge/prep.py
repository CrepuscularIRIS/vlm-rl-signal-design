from pathlib import Path
import sys,json,hashlib
from PIL import Image
O=Path(__file__).resolve().parent
panel=json.loads((O/'in.json').read_text())
cases={r['case']['uid']:r for r in panel}
for r in panel:r['uid']=r['case']['uid']
MODEL={x+t:'PROJECT_ROOT/evidence/eval_pair_credit_20261222_v1_'+arm+'_step51_formal_B11/model' for x,arm in [('i','immediate'),('d','delay')] for t in ('a51','b51')}
if Path('DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router').exists():
 MODEL.update({k:'DATA_ROOT/icml-checkpoint-backups/20261206_c2c_router/'+k.upper() for k in ['a51','b51']})
for c in 'id':
 for u in ['a51','b51']:MODEL[c+u]='DATA_ROOT/icml/latest_auc_20261225/'+c.upper()+'51'
sha=lambda b:hashlib.sha256(b).hexdigest()
def rows(i,tag):
 a=panel[i];t=tag[-3:]
 path=Path(a['path'])
 if 'a51' in MODEL:
    import localpath
    path=Path(localpath.paths[a['sha']])
 elif not path.exists():path=O.parent.parent/'evidence_return_20261224'/'images'/a['sha']
 assert sha(path.read_bytes())==a['sha'],(i,path)
 f=Image.open(path).convert('RGB')
 def show(b,expected):
    im=f.crop(b) if b else f
    size=tuple(expected[0])
    if im.size!=size:im=im.resize(size,Image.Resampling.LANCZOS)
    assert sha(im.tobytes())==expected[1],(i,b)
    return im
 ims=[show(b,e) for b,e in zip([None,a['box']],a['ims'])]
 im=ims[1];lo=im.resize(tuple(max(1,d//16) for d in im.size),Image.Resampling.BOX).resize(im.size,Image.Resampling.BILINEAR)
 assert sha(lo.tobytes())==a['lo'][1]
 out=[(j,raw,clean,r,show(b,e),k) for j,raw,clean,r,e,k,b in a['arms'][t]]
 return a['init'],a['bridge'],ims,lo,out,a['case']
if __name__=='__main__':
 import PIL
 print(PIL.__version__,len(panel))
 for i,a in enumerate(panel):
    p=Path(a['path'])
    if not p.exists() or sha(p.read_bytes())!=a['sha']:print('missing',i,a['sha'])
 for i in (0,30,55,150):rows(i,'ia51')
 print('passed')
