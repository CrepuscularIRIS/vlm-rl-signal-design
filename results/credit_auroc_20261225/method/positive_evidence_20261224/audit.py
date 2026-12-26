"""Rebuild both paths from the original states using an independent matrix map."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from credit import allocate

root = Path(__file__).resolve().parent
summary = json.loads((root/'summary.json').read_text())
for arm, saved in summary.items():
    source = root.parents[1]/saved['meta']['input']
    assert hashlib.sha256(source.read_bytes()).hexdigest() == saved['meta']['sha256']
    samples = []
    with gzip.open(root/(arm+'.csv.gz'), 'rt') as f:
        for x in csv.DictReader(f):
            p = json.loads(x['gold'])
            lengths = json.loads(x['lengths'])
            raw = allocate(p,lengths,normalize=False)
            n = len(lengths)
            # Each source sends 75% to itself (100% at t=1) and 25% to t-1.
            transform = np.eye(n)*.75 + np.eye(n,k=1)*.25
            transform[0,0]=1.
            e=np.maximum(0.,np.diff(p))
            total=float(e.sum())
            v=transform@e
            norm=total or 1.
            checks=[(raw.immediate,e),(raw.delayed,v),(json.loads(x['Immediate']),e/norm),
                    (json.loads(x['Delay']),v/norm),(json.loads(x['delta_I'])*np.array(lengths),e/norm),
                    (json.loads(x['delta_D'])*np.array(lengths),v/norm)]
            assert all(np.max(np.abs(u-w))<1e-12 for u,w in checks)
            samples.append([total,total/int(x['N']),int(x['old']=='True')/int(x['N']),v.sum()])
    a,b,c,d=np.sum(samples,axis=0)
    assert len(samples)==saved['all']['ready']
    assert math.isclose(a,d) and math.isclose(a,saved['all']['raw_dose'])
    assert math.isclose(b/c,saved['all']['raw_seq_ratio'])
    print(arm, len(samples), 'matrix and token totals verified')
