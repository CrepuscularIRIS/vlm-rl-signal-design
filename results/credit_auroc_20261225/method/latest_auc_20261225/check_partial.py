from pathlib import Path
import regrade as r
import pandas as pd
r.read_l=lambda:pd.read_csv('frame.csv').query('sample==True')
r.old=Path('qc')
for s in ['actor','sft']:
 if Path(s).is_dir():
    a,b=r.process(s,Path('.'))
    print(a.shape,b.shape)
