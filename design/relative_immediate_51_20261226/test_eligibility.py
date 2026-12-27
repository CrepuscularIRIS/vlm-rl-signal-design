"""Synthetic rows, benchmark sizes and control counts from the completed B51 panel."""
import csv,json
import pytest
import eligibility as gate

def write(p,data):
    p.write_text(json.dumps(data))

@pytest.fixture
def panel(tmp_path,monkeypatch):
    source=tmp_path/'evidence'
    q=source/(gate.DELAY+'_queue')
    q.mkdir(parents=True)
    write(q/'queue.exit',0)
    (q/'state').write_text('complete')
    counts=[(800,647),(800,669),(1919,1191),(1730,640),(345,137),(405,188),(106,41),(191,181),(2000,812)]
    rows=[(f'{b}/{i}',str(b),int(i<c)) for b,(n,c) in enumerate(counts) for i in range(n)]
    ids={u:b for u,b,_ in rows}
    with (q/'families.csv').open('w') as f:csv.writer(f).writerows((u,b,u) for u,b,_ in rows)
    monkeypatch.setattr(gate,'FAMILIES',gate.sha(q/'families.csv'))
    def fixture(delta,delta5):
        decision={}
        paths=[]
        for budget,change in ((11,delta),(5,delta5)):
            p=source/f'eval_{gate.DELAY}_step51_formal_B{budget}'
            p.mkdir(exist_ok=True)
            paths.append(p)
            for name in ('run.exit','queue.exit'):write(p/name,0)
            rec=dict(status='complete',questions=8296,benchmarks=9,run_id='fixture',
                source_checkpoint=str(source.parent/'outputs'/('grpo_fv1_'+gate.DELAY)/'ckpt/global_step_51'))
            if budget==11:rec.update(arm='RelativeDelay',new_formal_predictions=8296,step=51)
            else:rec.update(model='RelativeDelay',fresh_natural_B5_predictions=8296)
            write(p/'COMPLETION_RECEIPT.json',rec)
            write(p/'run_provenance.json',dict(run_id='fixture'))
            write(p/'plan.json',dict(n=dict(gate.Counter(ids.values())),budgets={'tools':budget},
                    samples=1,seed=20261017,temperature=.7,top_p=1))
            for name,key in [('cases.jsonl','CASES'),('split.json','SPLIT')]:
                write(p/name,'fixture')
                monkeypatch.setattr(gate,key,gate.sha(p/name))
            path=p/'paired_by_uid.csv'
            with path.open('w') as fp:
                w=csv.writer(fp)
                w.writerow(['uid','benchmark','RelativeDelay_correct','B51_correct'])
                for u,b,r in rows:
                    a=r+change if u==('0/0' if change<0 else '0/799') else r
                    w.writerow([u,b,a,r])
            a,b=gate.paired(path,ids)
            decision[f'B{budget}']=dict(macro=float(a),B51_macro=float(b),exceeds_B51=a>b)
            write(p/('RESULTS.json' if budget==11 else 'COMPARISON_RESULTS.json'),
                  dict(macro=dict(RelativeDelay=dict(accuracy=float(a)),B51=dict(accuracy=float(b)))))
        write(q/'decision.json',decision)
        return source,paths
    return fixture

@pytest.mark.parametrize('change,change5',[(0,1),(-1,1),(1,-1)])
def test_only_b11_decides(panel,change,change5):
    source,_=panel(change,change5)
    assert gate.evaluate(source)['eligible']==(change>0)

@pytest.mark.parametrize('damage',['missing','duplicate','failed','partial'])
def test_fails_closed(panel,damage):
    source,(b11,b5)=panel(1,1)
    if damage=='missing':(b5/'COMPLETION_RECEIPT.json').unlink()
    if damage=='failed':write(b5/'queue.exit',1)
    if damage=='partial' or damage=='duplicate':
        path=b11/'paired_by_uid.csv'
        lines=path.read_text().splitlines(keepends=True)
        lines[-1]=lines[1] if damage=='duplicate' else ''
        path.write_text(''.join(lines))
    with pytest.raises((KeyError,AssertionError,FileNotFoundError)):gate.evaluate(source)
