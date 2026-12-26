from paths import *
import subprocess,re,tarfile
prefix='SCRATCH_ROOT/datasets/rl_src_20261108/Mini-o3__VisualProbe_Hard/data/'
fs=json.load(open('missing.json'));names={f[len(prefix):]:h for h,f in fs.items()}
assert len(fs)==len(names) and all(f.startswith(prefix) for f in fs.values()) and all(re.fullmatch(r'visual_probe_hard_\d+.jpg',n) for n in names)
if fs:
 with subprocess.Popen(['timeout','150','ssh','-o','ConnectTimeout=10','-o','BatchMode=yes','GPU_HOST','cd '+prefix+' && tar cf - '+' '.join(names)],stdout=subprocess.PIPE) as p:
  with tarfile.open(fileobj=p.stdout,mode='r|') as f:
   for m in f:
    h=names[m.name];data=f.extractfile(m).read();assert hashlib.sha256(data).hexdigest()==h
    target=Path('DATA_ROOT/icml/premise_audit_20261219/sources',h);target.write_bytes(data);paths[h]=str(target)
  assert p.wait()==0
report()
