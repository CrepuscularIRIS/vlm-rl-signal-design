from pathlib import Path
import os
C=Path(os.environ['C'])
r=(C/'behavior_testbed/crossbench_reset_audit_20261203/cloud_recovery_F4K8_20261204/run.py').read_text()
r=r.replace("D=Path(__file__).resolve().parent","""import history
D0=Path(__file__).resolve().parent
D=D0.parent/('recovery_F4K8_cloud_20261204' if sys.argv[1]=='SFT' else 'sc_ab_20261204T164351Z/eval16')""")
r=r[:r.index(' p=argparse')]+""" a=NS(tag=sys.argv[1],preflight=False)
 a.model=json.load(open(D/'results'/(a.tag+'_receipt.json')))['model']
 assert Path(a.model).exists()
"""+r[r.index(' panel=json.load'):]
r=r.replace("out=D/'results'","out=D0/'results'").replace("pfpath=out/","pfpath=D/'results'/").replace("st=j['st'];_,r,plen,_=R.render_fast(st,proc)","""st=j['st'];req_st,keep=history.project(st,'latest')
   _,r,plen,_=R.render_fast(req_st,proc)
   assert len(req_st.images)==r['prompt_token_ids'].count(151655)==2
   j.setdefault('visibility',[]).append([list(keep),plen])""")
r=r.replace("dict(**base_output(j),Y=","dict(**base_output(j),visibility=j['visibility'],Y=").replace("for arm in ('F','F0','K')","for arm in ('K',)").replace("==2432","==1216").replace("max_num_seqs=48","max_num_seqs=96").replace("range(0,len(panel),6)","range(0,len(panel),12)").replace("panel[i:i+6]","panel[i:i+12]").replace("min(i+6,","min(i+12,")
Path('kdraw.py').write_text(r)
r=(C/'gold_visual_20261212/readout.py').read_text().replace('import run_train_sgr as R','import run_train_sgr as R\nfrom view import latest').replace("[rank::4]","[rank::1]").replace("out=D/'rows'","out=D/'vis'").replace("            k=h['env'].crops","            h=latest(h)\n            k=h['env'].crops").replace("h['grid'],h['env'].boxes)","h['grid'],[h['env'].boxes[0],h['env'].boxes[-1]])")
r=r.replace("                    z=score(h,'intervene')","                    z=score(h,'intervene')")
Path('visual.py').write_text(r)
