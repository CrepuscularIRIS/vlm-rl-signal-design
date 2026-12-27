"""Recompute aggregate evidence for a closed prefix of a Full run. No per-example exports."""
import csv,json,math,sys
from collections import Counter
from pathlib import Path
from itertools import islice
def audit(folder,n):
    def load(name,count):
        with (folder/name).open() as f:
            a=list(map(json.loads,islice(f,count)))
            assert len(a)==count
            return a
    gates=load("stage_gate.jsonl",n)
    ledger=load("cost_rollouts.jsonl",sum(g["gf"]["groups"]*8 for g in gates))
    pos=0
    for st,g in enumerate(gates,1):
        c=g['gf'];m=c['by_group']['mixed']
        assert g['step']==st and not g['early_stop'] and not c['B0'] and c['variant']=='full'
        assert len(g['actor'])==4 and all(x['grad_finite'] and x['frozen_unchanged'] for x in g['actor'])
        rows=ledger[pos:pos+8*c['groups']];pos+=len(rows)
        counts=Counter()
        for row in rows:
            assert row['step']==st
            counts['base_seq']+=abs(row['stock'])
            t=row.get('fw')
            if not t or not t['second_turns']:continue
            counts['selected']+=1
            j=t['second_turns'][0];ld=t['lowres'];p=t['gold'];log=t['log_gold']
            band={'G2':.06209738914294238,'G4':.01}[row['kind']]
            assert j==next(k for k in range(2,len(p)) if abs(p[k-1]-p[k-2])<=band and p[k]>max(p[k-1],p[k-2])+band)
            v=max(0.,min(p[j]-p[j-1],p[j]-ld['ld']))
            h=ld.get('hist_log',[])
            assert len(h)==(j-1 if v else 0)
            counts['history']+=2*len(h)
            peak,i=max([(0.,0)]+[(log[j]-b-max(0.,log[j-1]-a),k) for k,(a,b) in enumerate(h,1)])
            if not peak:i=0
            rho=.25*min(1.,-p[j]*math.expm1(-peak)/v) if v else 0.
            lengths=t['lengths'];M=.3*abs(row['stock'])*min(1.,v/.07)*lengths[j-1]
            assert i==t['receiver'] and abs(rho-t['proposed_rho'])<1e-10
            assert abs(M-t['requested_mass'])<1e-9
            counts['positive_base_seq']+=abs(row['stock']) if v>0 else 0.
            counts['positive_value']+=int(v>0)
            counts['supported']+=int(M>0)
            counts['planned']+=int(M*rho>0)
            masses=[a*b for a,b in zip(t['actual_delta'],lengths,strict=True)]
            assert abs(sum(masses)-M)<4e-4
            assert all(a>=0 and (k==j or k==i or a==0) for k,a in enumerate(masses,1))
            front=masses[i-1] if i else 0.
            assert abs(front-M*rho)<4e-4
            counts['rounded_front']+=int(M*rho>0 and not front)
            if M*rho>0 and not front:
                import struct
                base=row['stock']
                assert t['intended_delta'][i-1]>0
                assert struct.pack('f',base+t['intended_delta'][i-1])==struct.pack('f',base)
            counts['active']+=int(front>0)
            counts['remote']+=int(front>0 and i<j-1)
            counts['active_'+('success' if row['Y'] else 'failure')]+=int(front>0)
            counts['mass']+=sum(masses);counts['front']+=front
            counts['mass_seq']+=sum(masses)/row['policy_tokens']
            counts['front_seq']+=front/row['policy_tokens']
        for k,v in dict(positive_value=m['supported']+m.get('zero_stock',0),supported=m['supported'],planned=c['transfers'],active=c['actual_transfers'],history=c['history_logical'],selected=c['h_rows'],mass=c['mass'],front=m['front_mass'],mass_seq=c['h_seq_l1'],front_seq=m['front_seq']).items():
            assert abs(counts[k]-v)<1e-7,(st,k,counts[k],v)
        yield dict(step=st,groups=c['groups'],rows=len(rows),eligible=c['eligible'],**counts,hd_requests=c['requested'],hd_unique=g['gold_inputs'],ld_physical=g['ld_physical'],history_physical=g['history_physical'],history_critical_seconds=g['history_critical_s'],step_seconds=g['timing']['step'])
if __name__=='__main__':
    data=list(audit(Path(sys.argv[1]),int(sys.argv[2])))
    w=csv.DictWriter(sys.stdout,fieldnames=sorted(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
