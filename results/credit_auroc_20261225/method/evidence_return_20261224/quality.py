from stats import *
def assess(tag):
    rows=list(map(json.loads,open(tag+'.jsonl')))
    assert len(rows)==152 and {x['i'] for x in rows}==set(range(152))
    checks=[r['check'] for r in rows if r['check'] is not None]
    h=pd.read_csv(tag+'_half.csv')
    d=pd.read_csv(tag+'_slots.csv').query("crop==1")
    info=json.load(open('inputs.json'))[tag[-3:]]
    assert len(h)==304 and len(d)==info['crop']
    assert all(np.isfinite(d[v]).all() for v in ['raw_odds','clean_odds','depend','weighted' if 'weighted' in d else 'raw_weighted'])
    bad={r['uid'] for r in info['token_differences']}
    checked={r['uid'] for r in rows if r['check'] is not None}
    hold=bad|checked
    a=[];m=['raw_gate','raw_positive','raw_surplus','raw_odds','clean_surplus','clean_odds','raw_weighted','depend']
    for key,rm in [('token_diff',bad),('token_or_check',hold)]:
        a+=stats(h[~h.uid.isin(rm)],key,'guide',m,'raw_gate')
        a+=stats(d[~d.uid.isin(rm)].assign(rise=d.R>d.U),key,'rise',m,'raw_gate')
    pd.DataFrame(a).to_csv(tag+'_robust.csv',index=False)
    ret=dict(n=len(rows),crops=len(d),mem=max(x['mem'] for x in rows),sec=sum(x['sec'] for x in rows),checks=len(checks),maxdiff=max(checks),meddiff=np.median(checks),nwarn=sum(v>=.06 for v in checks),bad_families=len(bad),guidance_tied=int(sum(h.L==0)),positive=int(h.guide.sum()),both=int(h.both.sum()),negative=int(sum(h.L<0)),agree=int(sum(h.guide & (h.Lc>0))),score_gate=int(d.raw_gate.sum()),meanL=h.L.mean())
    return ret
if __name__=='__main__':
 out={t:assess(t) for t in ('a51','b51')};print(out)
 Path('quality.json').write_text(json.dumps(out,indent=2))
