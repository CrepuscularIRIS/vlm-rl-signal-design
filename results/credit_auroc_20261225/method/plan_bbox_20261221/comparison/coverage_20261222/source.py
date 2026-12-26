import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from data import ps,sha,json
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
def check(h):
 p=Path(ps[h])
 assert sha(p.read_bytes())==h,h
 with Image.open(p) as im:return h,im.size
with ThreadPoolExecutor(3) as pool:dims=dict(pool.map(check,ps))
(root/'dims.json').write_text(json.dumps(dims))
print(len(dims))
