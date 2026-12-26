import pyarrow.parquet as pq
from paths import *
target=Path('DATA_ROOT/icml/premise_audit_20261219/sources')
for f in Path('DATA_ROOT/huggingface/bench_downloads/MMMU__MMMU_Pro').glob('standard (10*/*.parquet'):
 p=pq.ParquetFile(f);print(p.schema_arrow.names,flush=True)
 for batch in p.iter_batches(batch_size=20):
  for row in batch.to_pylist():
   for k,obj in row.items():
    if not isinstance(obj,dict) or not obj.get('bytes'):continue
    data=obj['bytes'];h=hashlib.sha256(data).hexdigest()
    if h in wanted and h not in paths:
     (target/h).write_bytes(data);paths[h]=str(target/h)
report()
