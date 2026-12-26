from paths import *
import pyarrow.parquet as pq,base64
target=Path('DATA_ROOT/icml/premise_audit_20261219/sources')
for k in (4,8):
 f=next(Path('DATA_ROOT/huggingface/hub/datasets--DreamMr--HR-Bench/snapshots').glob(f'*/hr_bench_{k}k.parquet'))
 unique=set()
 for batch in pq.ParquetFile(f).iter_batches(batch_size=5,columns=['image']):
  for v in batch.column('image'):
   data=base64.b64decode(v.as_py()); h=hashlib.sha256(data).hexdigest()
   if h in wanted and h not in unique:
    unique.add(h)
    (target/h).write_bytes(data)
 print(k,len(unique),flush=True)
