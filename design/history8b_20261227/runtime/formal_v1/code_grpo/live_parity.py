"""One initial parity check on shared inputs. No test results enter calibration."""
from collections import Counter
import json,os,math
from pathlib import Path
from PIL import Image

def compare(engine,processor):
    import torch
    if torch.distributed.get_rank()!=0 or int(os.environ['SC_RESUMED_STEP'])!=0:return
    work=Path(__file__).resolve().parents[3]
    out=work/'step1_parity.json'
    if out.exists():return
    base=work/'parity_inputs'
    panel=json.loads((base/'histories.json').read_text())
    refs=json.loads((work/'reference.json').read_text())['rows']
    assert panel['model']==os.environ['MODEL'] and len(panel['rows'])==len(refs)==29
    from joint_credit import score_batch
    stats=Counter()
    result=[]
    for start in range(0,len(refs),8):
        req=[]
        batch=refs[start:start+8]
        for r,ref in zip(panel['rows'][start:start+8],batch,strict=True):
            assert (r['uid'],r['depth'])==(ref['uid'],ref['depth'])
            images=[]
            for name in r['images']:
                with Image.open(base/name) as im:images.append(im.convert('RGB'))
            req.append((r['ids'],r['grid'],images,r['depth'],ref['target'],r['cap']))
        for ref,pair in zip(batch,score_batch(engine,processor,req,stats,with_log=True),strict=True):
            assert pair is not None
            prob,logp=pair
            assert math.isfinite(logp) and logp<=0 and math.isclose(prob,math.exp(logp),rel_tol=1e-12,abs_tol=1e-300)
            v=prob if ref['target']['group']=='G2' else logp
            result.append(dict(uid=ref['uid'],depth=ref['depth'],kind=ref['target']['group'],hf=ref['hf'],online=v,log_gold=logp,gold=prob))
    errors={k:max(abs(r['hf']-r['online']) for r in result if r['kind']==k) for k in ('G2','G4')}
    bands={k:max(.01,2*e) for k,e in errors.items()}
    res=dict(model=panel['model'],families=len(set(r['uid'] for r in result)),histories=len(refs),
             max_abs_diff=max(errors.values()),errors=errors,bands=bands,stats=dict(stats),rows=result)
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(res,indent=2,allow_nan=False))
    assert res['max_abs_diff']<.1,errors
    tmp.replace(out)
