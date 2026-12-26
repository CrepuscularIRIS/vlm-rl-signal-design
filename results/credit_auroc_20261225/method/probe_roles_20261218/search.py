import sys,json
sys.path.insert(0,'USER_HOME/.codex/skills/paper-search/scripts')
from search_papers import search_papers
from postprocess import dedup,rank
qs=['linear probes process reward model','hidden states credit assignment reasoning','probe reinforcement learning reasoning correctness']
res=search_papers(query=qs,start_year=2024,end_year=2026,max_results=5)
json.dump(res,open('raw.json','w'),ensure_ascii=False)
print({k:len(v) for k,v in res.items()})
r,_=rank(dedup(res),qs)
json.dump(r,open('search.json','w'),ensure_ascii=False)
print(len(r))
