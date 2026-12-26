"""Count exact matches of recorded text and rectangle, not inferred policy states."""
import pandas as pd,json,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent
z=pd.read_csv(O.parent/'pair_bench_20261224/paired.csv.gz',keep_default_na=False).set_index('uid')
digests={}; t={}
for a,n in zip('BID',['sc_ab','*immediate','*delay']):
 files=sorted(Path('DATA_ROOT/icml/pair_bench_20261224').glob('eval_'+n+'*/tasks/*/trajectories.jsonl'))
 assert len(files)==77
 rows={}
 for f in files:
    digests[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
    for x in map(json.loads,f.open()):
        u=x['uid'];assert u not in rows
        rows[u]=(x['initial_prompt'],x['turns'][0]['text'] if x['turns'] else None,x['boxes_abs'][0] if x['boxes_abs'] else None,x['n_crops'],int(x['strict']['correct']),x['images'])
 d=pd.DataFrame.from_dict(rows,orient='index',columns=['prompt','text','box','c','y','images']).loc[z.index]
 assert len(rows)==8296 and d.c.eq(z[a+'c']).all() and d.y.eq(z[a]).all()
 t[a]=d
result=[]
for a,b in ['IB','DB','DI']:
 x,y=t[a],t[b]
 crop=(x.c>0)&(y.c>0);same_box=x.box.eq(y.box)&crop;same=same_box&x.text.eq(y.text)&x.prompt.eq(y.prompt)&x.images.eq(y.images)
 morex=x.c>=2;morey=y.c>=2
 result.append(dict(contrast=a+b,same_initial=(x.prompt.eq(y.prompt)&x.images.eq(y.images)).sum(),both_crop=sum(crop),same_box=sum(same_box),same_first=sum(same),only_new_more=sum(same&morex&~morey),only_old_more=sum(same&morey&~morex)))
df=pd.DataFrame(result);df.to_csv(O/'prefix.csv',index=False);print(df.to_string(index=False))
(O/'prefix_sources.json').write_text(json.dumps(digests,indent=1))
