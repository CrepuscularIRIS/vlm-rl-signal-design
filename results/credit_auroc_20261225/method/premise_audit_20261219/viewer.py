from audit import *
import csv,html
def generate(rows,users,name):
 labels={'V':'视觉误读','N':'未取得所需视图','B':'条件或对象错配','R':'推理 / 计算 / 知识','P':'未正常提交','S':'提交或判分歧义','U':'证据不足','C':'正确','?':'未完成'}
 arms=['A51','B51','SG51']
 z=[]
 reread={}
 if Path('probe/paired.csv').exists():
  for m in arms:
   cases={a['case']['uid']:a for a in json.load(open('probe/'+m+'.json'))}
   for a in map(json.loads,open('probe/receipt/'+m+'_results.jsonl')):
    u=a['uid'];v=reread.setdefault((u,m),{'pct':round(100*cases[u]['geometry']['min_each'],2),'raw':[],'neutral':[],'supplement':[]})
    v[a['variant']].append([a['ans'],a['y'],a['text']])
 for u in users:
  c=Q[u];q=[u,c['question'],c['answer'],[Path(paths[h]).as_uri() for h in B[u]['imgs']]]
  for m in arms:
   x=D[u][m];a=rows[u,m]
   q.append([labels[a['primary']],x['n'],x['end'],a['screen_reason'],a['screen'],a['second'],int(a['dual']),a['early_quote'],a['late_quote'],a['second_reason'],x['b'],[t.split('<grounding>')[0].replace('<think>','').replace('</think>','').strip() for t in x['t']],int(a['post']),a['primary'],int(a['quote_ok']),reread.get((u,m))])
  z.append(q)
 data=json.dumps(z,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e')
 Path(name).write_text(Path('template.html').read_text().replace('@@JSON@@',data))
if __name__=='__main__':
 rows={(a['uid'],a['arm']):a for a in csv.DictReader(open('trajectories.csv',encoding='utf-8-sig'))}
 users=sorted(idx,key=lambda u:(u!='mme_lite:10605',-sum(int(rows[u,m]['dual']) for m in D[u]),u))
 generate(rows,users,'inspect.html')
