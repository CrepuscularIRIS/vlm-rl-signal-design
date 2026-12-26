from pathlib import Path
import pandas as pd
import json
p=Path(__file__).resolve().parent
data={f:json.loads(pd.read_csv(p/(f+'.csv')).to_json(orient='records',double_precision=5)) for f in ['matched','observed','formal']}
s=(p/'template.html').read_text()
(p/'explore.html').write_text(s.replace('/*DATA*/',json.dumps(data,separators=(',',':'))))
