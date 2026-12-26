"""Offline inference for the two G8 horizon probes; no torch required."""
from pathlib import Path
import numpy as np

def predict(hidden,stage):
    """root: mean total crops. after_first: expected extra crops given another delivery."""
    if stage not in ('root','after_first'):
        raise ValueError('choose root or after_first')
    h=np.asarray(hidden,dtype=np.float64)
    if h.ndim==0 or h.shape[-1]!=2560 or not np.isfinite(h).all():
        raise ValueError('expected finite [...,2560] vectors before the behavior token')
    w=np.load(Path(__file__).with_name(stage+'_g8.npy'),allow_pickle=False)
    bounds=(0,5) if stage=='root' else (1,4)
    return np.clip(h@w[1:]+w[0],*bounds)
