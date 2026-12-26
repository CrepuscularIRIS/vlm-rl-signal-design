from pathlib import Path
import re,json
jobs=[dict(log='B first (times from console)',gpu=0,start=1797908932,end=1797909074,status=143)]
for f in ['S.first','S.second','B.second','S','B','B.first','B.last']:
 text=Path(f+'.log').read_text()
 tag,gpu,start=re.search(r'START (\w) (\d) (\d+)',text).groups()
 code,end=re.search(r'EXIT (\d+) (\d+)',text).groups()
 jobs.append(dict(log=f,gpu=int(gpu),start=int(start),end=int(end),status=int(code)))
for j in jobs:j.update(seconds=j['end']-j['start'])
for i in (0,1):
 z=sorted([j for j in jobs if j['gpu']==i],key=lambda j:j['start'])
 assert all(v['end']<=w['start'] for v,w in zip(z,z[1:]))
s=sum(j['seconds'] for j in jobs)
assert s<=3600
print(json.dumps(dict(jobs=jobs,total_seconds=s,gpu_hours=s/3600),indent=2))
