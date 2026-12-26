"""One-scalar offline readout. Only for the archived Qwen3-VL first-crop setup."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def horizon(hidden):
    """Estimate subsequent delivered crops among natural paths that deliver again."""
    x=np.asarray(hidden,dtype=np.float64)
    if x.ndim<1 or x.shape[-1]!=2560 or not np.isfinite(x).all():
        raise ValueError('expected a finite [...,2560] pre-behavior last-layer vector')
    w=np.load(root/'more_cost_H.npy',allow_pickle=False)
    return np.clip(x@w[1:]+w[0],1.,4.)

if __name__=='__main__':
    import json
    b=root.parent/'state_bank_20261218/bank'
    with np.load(b/'heads.npz') as h:
        np.save(root/'more_cost_H.npy',h['more_cost__H'],allow_pickle=False)
    with np.load(b/'hidden.npz') as h:
        pred=horizon(h['H']);keys=h['key']
    labels=[json.loads(s) for s in (b/'probe.jsonl').open()]
    assert keys.tolist()==[r['key'] for r in labels]
    mask=np.array([r['fold']==-1 for r in labels])
    assert mask.sum()==1094
    err=np.max(abs(pred[mask]-np.array([r['more_cost__H'] for r in labels])[mask]))
    assert err<1e-10
    print('verified',sum(mask),'held-out predictions, max difference',err)
