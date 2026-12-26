from pathlib import Path as P
s=P('local_k8.py').read_text().split('def run():')[0].replace("from vllm import LLM,SamplingParams","")
s+="""
def replay(c, keep, proc):
 assert not keep
 return R.replay(dict(case=dict(c['case'],images=[c['source']]),trajectory=c['trajectory']),proc,1,clean=False,stop=False)
"""
P('kreplay.py').write_text(s)
s=P('kread.py').read_text()
s=s[:s.index("E=Path(")]+'''
import kreplay as K
from kreplay import replay
b=K.F
'''+s[s.index('read=lambda'):]
s=s.replace("    os.environ['CUDA_VISIBLE_DEVICES']='' if check else str(rank)","").replace("    from freeze_panel import K, signature, replay, WORK","")
s=s.replace("path=E.parent/'outputs/sft_fv2beh4kch_q3vl4b'","path=Path(os.environ['SFT'])").replace("    old=lines(b/'results/B.jsonl')","""    assets=read(K.D/'LOCAL_ASSETS.json')
    for c in panel.values():c['source']=assets[c['uid']]
    old=lines(K.D.parent/'v6_min_training_20261206/step16_audit/baselines/results/B.jsonl')""").replace("new=lines('results/B.jsonl')","new=lines('records/results/B.jsonl')")
s=s.replace("signature(base,proc)['prefix_sha']","K.ph(base,proc)").replace("idx%4!=rank","idx%2!=rank").replace("f'kread/","f'records/kread/")
s=s.replace("    proc=K.AutoProcessor","    Path('records/kread').mkdir(exist_ok=True)\n    proc=K.AutoProcessor")
s=s.replace("        for stage,archive", "        for stage,archive")
P('klocal.py').write_text(s)
