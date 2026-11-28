import pathlib,json,collections,hashlib,sys
root=pathlib.Path(sys.argv[1]).resolve()/'outputs'
for p in sorted(root.glob('grpo_fv1_q4b*/rollouts.jsonl')):
 if not p.exists():continue
 a=collections.defaultdict(lambda:[0,0.,0,0.,0,0.,0]);h=hashlib.sha256();bad=0
 with p.open('rb') as f:
  for line in f:
   h.update(line)
   try:r=json.loads(line);s=r['step'];q=r.get('qid','').split(':'); g=q[1] if len(q)>2 and q[0]=='P2' else 'unmapped';g=g if g in ('zwz2','vp','mme','zwz2_multi','zwz2_multi_region_vqa') else 'other_or_unmapped';v=a[s,g];v[0]+=1
   except Exception:bad+=1;continue
   for i,k in [(1,'correct'),(3,'crops'),(5,'gen_tokens')]:
    if isinstance(r.get(k),(int,float)):v[i]+=r[k];v[i+1]+=1
 rows=[dict(step=s,source=g,n=v[0],correct_mean=v[1]/v[2] if v[2] else None,correct_n=v[2],crops_mean=v[3]/v[4] if v[4] else None,crops_n=v[4],gen_tokens_mean=v[5]/v[6] if v[6] else None,gen_tokens_n=v[6]) for (s,g),v in sorted(a.items())]
 print(json.dumps(dict(run=p.parent.name,sha256=h.hexdigest(),malformed=bad,rows=rows)),flush=True)
