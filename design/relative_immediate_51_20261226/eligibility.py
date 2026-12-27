"""One-shot launch eligibility from completed, matched evaluations. No GPU imports."""
from fractions import Fraction
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys,os,datetime

DELAY='relative_delay_51_20261225_v1'
TAG='relative_immediate_51_20261226_v1'
FAMILIES='b21d40e33dc162abdb317ce5753eebf9423e4cd5ce1412ba70b6fe2212e847ef'
CASES='dcfca1b4906b122c891ccf9844bd0747cc40047978909b1c52340b38703d0340'
SPLIT='ce01012d723a6138b022acff0d2e1ca792ee9879ca915e9dcc8169d03b0dcbd7'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def paired(path,ids,arm='RelativeDelay',ref='B51'):
    remaining=dict(ids)
    totals=Counter(ids.values())
    assert len(remaining)==8296 and len(totals)==9
    left,right=Counter(),Counter()
    with path.open() as fp:
        for row in csv.DictReader(fp):
            b=remaining.pop(row['uid'])
            assert b==row['benchmark']
            a,r=int(row[arm+'_correct']),int(row[ref+'_correct'])
            assert a in (0,1) and r in (0,1)
            left[b]+=a
            right[b]+=r
    assert not remaining
    return tuple(sum(Fraction(c[b],9*n) for b,n in totals.items()) for c in (left,right))

def evaluate(evidence):
    q=evidence/(DELAY+'_queue')
    assert read(q/'queue.exit')==0 and (q/'state').read_text().strip()=='complete'
    assert not (q/'failure').exists() and sha(q/'families.csv')==FAMILIES
    ids={u:b for u,b,_ in csv.reader((q/'families.csv').open())}
    decision=read(q/'decision.json')
    out={}
    for budget in (11,5):
        key='B'+str(budget)
        root=evidence/f'eval_{DELAY}_step51_formal_{key}'
        assert read(root/'run.exit')==0 and not (root/'failure').exists()
        if budget==5:assert read(root/'queue.exit')==0
        rec=read(root/'COMPLETION_RECEIPT.json')
        assert rec['status']=='complete' and rec['questions']==8296 and rec['benchmarks']==9
        assert rec.get('arm',rec.get('model'))=='RelativeDelay'
        assert rec['run_id']==read(root/'run_provenance.json')['run_id']
        assert Path(rec['source_checkpoint'])==evidence.parent/'outputs'/('grpo_fv1_'+DELAY)/'ckpt/global_step_51'
        if budget==5:assert rec['fresh_natural_B5_predictions']==8296
        else:assert rec['new_formal_predictions']==8296 and rec['step']==51
        plan=read(root/'plan.json')
        assert plan['budgets']=={'tools':budget} and plan['n']==dict(Counter(ids.values()))
        assert (plan['samples'],plan['seed'],plan['temperature'],plan['top_p'])==(1,20261017,0.7,1.)
        assert sha(root/'cases.jsonl')==CASES and sha(root/'split.json')==SPLIT
        path=root/'paired_by_uid.csv'
        a,b=paired(path,ids)
        report=read(root/('RESULTS.json' if budget==11 else 'COMPARISON_RESULTS.json'))
        for x,y,z in [(a,'RelativeDelay','macro'),(b,'B51','B51_macro')]:
            assert abs(float(x)-report['macro'][y]['accuracy'])<1e-10
            assert abs(float(x)-decision[key][z])<1e-10
        assert decision[key]['exceeds_B51']==(a>b)
        if budget==11:
            assert abs(float(b)-.58192370626)<1e-10
            eligible=a>b
        out[key]=dict(delay=float(a),B51=float(b),exact_delta=str(a-b),run_id=rec['run_id'],paired_sha=sha(path))
    return dict(eligible=eligible,**out)

def validate_publication(root):
    pub=read(root/'github.json')
    assert len(pub['commit'])==40 and all(c in 'abcdef0123456789' for c in pub['commit'])
    assert pub['repository']=='CrepuscularIRIS/vlm-rl-signal-design' and pub['verified']
    assert pub['manifest_sha256']==sha(root/'release.sha256')
    assert pub['runner_sha256']==sha(root/'runner.sha256')
    return pub['commit']

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    assert __debug__ and root.name==TAG and (root/'package/RUN_TAG').read_text().strip()==TAG
    commit=validate_publication(root)
    result=evaluate(root.parent)
    result.update(commit=commit,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if sys.argv[1:]==['--check']:
        assert result['eligible']
        prior=read(root/'gate.json')
        assert all(result[k]==prior[k] for k in ('eligible','B11','B5','commit'))
    else:
        assert not sys.argv[1:]
        with (root/'gate.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))
    sys.exit(0 if result['eligible'] else 10)
