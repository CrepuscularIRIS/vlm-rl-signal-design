from pathlib import Path
D=Path('dev152')
R=Path('../../ideaspark_run/condition-continue-credit/behavior_testbed/next_action_20261222/expand152')
for f in ['slots.jsonl','panel.jsonl']:
 (D/f).write_bytes((R/f).read_bytes())
s=(R/'propose.py').read_text().replace('from preflight import *','from project import *\nD=out').replace("['a51','b51']","['sft']").replace('range(5,len(panel))','range(len(panel))').replace('engine=LLM','assert native.MODEL[tag]==os.environ["SFT"]\n    engine=LLM').replace('enforce_eager=True','enforce_eager=False').replace('max_num_seqs=32','max_num_seqs=64').replace('len(ids),2','len(ids),4').replace('ix+2','ix+4')
(D/'propose_sft.py').write_text(s)
s=(R/'replay_bank.py').read_text().split('def checksum')[0].replace('from preflight import *','from project import *\nD=out').replace("tags=['a51','b51']","tags=['sft']").replace('if i<5:', 'if False:').replace('if i>=5:', 'if True:')
s=s[:s.index('                if False:')]+s[s.index("            else:assert bank"):]
(D/'bank_sft.py').write_text(s+'\nmake()\n')
s=Path('../evidence_return_20261224/prep.py').read_text()
s='from project import *\nO=E=out\nfrom PIL import Image\n'+s[s.index('bank=json'):s.index("if __name__")]
(D/'prep.py').write_text(s)
s=Path('../latest_auc_20261225/bridge/read.py').read_text()
s=s[:s.index('old=')]+s[s.index('start=time'):]
s=s[:s.index(' ref=old')]+""" lp={}
 for im1,code in [(lo,'low'),(im[1],'ll')]:
    h,s1=go(package(bridge,[im1]),s0,qs[1]['tail']);g1=read(h,qs[1])
    for j,raw,*_ in out:
        s1[0].crop(s1[1]);ids=torch.tensor([enc(raw)],device='cuda')
        pos=torch.arange(s1[2],s1[2]+ids.size(1),device='cuda')[None,None].expand(3,1,-1)
        hh=net.model.language_model(input_ids=ids,position_ids=pos,past_key_values=s1[0],use_cache=True,return_dict=True).last_hidden_state[0]
        lp[j,code]=ll(hh,raw)
"""+s[s.index(' arr=[];'):]
s=s[:s.index('            assert oldarr')]+"""            values.update(ll=lp[j,'ll'],low=lp[j,'low'])
"""+s[s.index('            if check is None'):]
(D/'read_sft.py').write_text(s)
s=(D/'sft_reader.py').read_text().replace('bank=json.loads((D/', 'bank=json.loads((outdir/').replace('j%2!=part','part>=0 and j%2!=part').replace('run(int(sys.argv[1][-1]))','run(int(sys.argv[1]))').replace('enforce_eager=True','enforce_eager=False')
(D/'sft_reader.py').write_text(s)
s=(D/'grade_latest.py').read_text().split('old=json')[0];s=s[:s.index('for f in')]+s[s.index('bank=json'):];s=s.replace('==4527','==len(bank)')
(D/'grade_latest.py').write_text(s)
