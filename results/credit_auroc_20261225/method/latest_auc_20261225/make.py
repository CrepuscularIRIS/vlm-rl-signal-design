from pathlib import Path
import os
C=Path(os.environ['C'])
r=Path('remote_source.txt').read_text().split("if __name__")[0]+"""if __name__=='__main__':main(int(sys.argv[1]))\n"""
r=r.replace('from gold_scores import gold_scores','from view import latest').replace("D/'panel.json'","D/'design.json'").replace('[rank::3]','[rank::4]')
r=r[:r.index('            scores=gold_scores')]+'''            levels=None
'''+r[r.index('            requests=[]'):]
r=r.replace('st=states[k];','st=latest(states[k]);').replace('temp=P.fork(st);','temp=P.fork(states[st["env"].crops]);')
r=r.replace("dict(Y=y,valid=valid","dict(Y=y,nimg=len(st['images']),nt=len(st['ids']),valid=valid")
Path('expand.py').write_text(r)
r=(C/'gold_condition_20261212/readout.py').read_text().replace('import run_train_sgr as R','import run_train_sgr as R\nfrom view import latest')
r=r.replace("            key=(P.digest(h","            h=latest(h)\n            key=(P.digest(h").replace('ans=dict(state=','ans=dict(nimg=len(h["images"]),nt=len(h["ids"]),state=')
Path('readout.py').write_text(r)
