import glob,json,time,collections,statistics
for root in ['receipts','review']:
 t=[json.load(open(f)) for f in glob.glob(root+'/*.json')]
 t.sort(key=lambda x:x['time']);now=time.time()
 if not t:continue
 z=[a for a in t if a['time']>=now-90]
 print(root,len(t),'traces',sum(len(a['valid']) for a in t),'missing',sum(len(a['keys'])-len(a['valid']) for a in t),'last90s',len(z),'lag',int(now-t[-1]['time']),'mean_lat',round(statistics.mean(a['seconds'] for a in z),1) if z else '-')
 if root=='review':print(collections.Counter((v[0],v[-1]) for a in t for v in a['valid'].values()))
 else: print(collections.Counter(v[0] for a in t for v in a['valid'].values()),collections.Counter(v[1] for a in t for v in a['valid'].values()))
print(collections.Counter(x['err'] for x in map(json.loads,open('journal.jsonl'))))
