"""Frozen G0 answer content. MC scores normalized over genuine choice labels."""
import re,math
def suffix(tok,k,target):
    gold=str(target['ground_truth']).strip()
    if not gold or '<' in gold or '>' in gold:raise ValueError('invalid gold')
    enc=lambda x:tok.encode(x,add_special_tokens=False)
    head=enc(f'<think>\nStep {k+1} | commit\nI will answer.\n</think>\n')
    if target['group']=='G2':
        letters=list(dict.fromkeys(re.findall(r'(?m)^\s*\(?([A-Z])[).:]\s*',target['question'])))
        if letters not in [list('ABCD'),list('ABCDE')] or gold not in letters:raise ValueError('invalid choices')
        opts=[enc('>'+a) for a in letters]
        assert all(len(a)==1 for a in opts)
        pre=head+enc('<answer')
        assert pre+opts[letters.index(gold)]+enc('</answer>')==head+enc('<answer>'+gold+'</answer>')
        return pre,[v[0] for v in opts],letters.index(gold)
    if target['group']!='G4':raise ValueError('unknown training target')
    return head+enc('<answer>'),enc(gold),None
def combine(lp,j):
    assert lp and all(math.isfinite(v) for v in lp)
    if j is None:return math.fsum(lp)/len(lp)
    top=max(lp)
    return math.exp(lp[j]-top)/math.fsum(math.exp(v-top) for v in lp)
