import re
def commit(r):
    if r['arm']=='K':
        if r['terminal']!='answer':return None
        turn=r['turns'][-1]
    else:
        if not r['legal']:return None
        turn=r['prefill_retry'] or r['original_attempt']
    m=re.fullmatch(r'(<think>\s*Step \d+ \| commit\n.*?</think>\s*)<answer>.*?</answer>\s*',turn['text'],re.S)
    assert m and '<answer>' not in m[1],(r['uid'],turn['text'])
    return m[1]
def templates(k):
    h=f'<think>\nStep {k+1} | commit\n'
    src=f'observation_{k}' if k else 'original_image'
    wrap=lambda s:h+s+'\n</think>\n'
    return {'G0':wrap('I will answer.'),'G1':h+'</think>\n','G2':wrap(f'I use the visible details in [{src}] and the available views to answer the question.'),'GC':wrap('I will commit.'),'GD':''}
def make(tok,k,case,heads):
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    y=str(case['answer'])
    choices=list(case['choices'] or {})
    assert y and not ('<' in y or '>' in y)
    tail=enc('<answer>'+y+'</answer>')
    common=f'<think>\nStep {k+1} |'
    first=enc(common)
    words=[enc(common+' '+w)[len(first):] for w in ['locate','re_examine','fallback','commit','abstain']]
    assert list(map(len,words))==[1,3,1,1,2] and len({w[0] for w in words})==5 and words[3]==[5266]
    for name,head in heads.items():
        pre=enc(head)
        if name=='G0':assert pre[:len(first)+1]==first+[5266],(name,head)
        ids=pre+tail
        assert ids==enc(head+'<answer>'+y+'</answer>')
        # Offsets are from first suffix token, so logit at start-1 predicts start.
        info=dict(name=name,ids=ids,wrapped=len(pre))
        if name=='G0':info.update(action=len(first),words=[w[0] for w in words])
        if choices:
            tokens=[enc('>'+w) for w in choices]
            assert all(len(w)==1 for w in tokens)
            start=len(pre)+len(enc('<answer'))
            assert ids[start:]==tokens[choices.index(y)]+enc('</answer>')
            info.update(mc=start,options=[w[0] for w in tokens],target=choices.index(y))
        else:
            start=len(pre)+len(enc('<answer>'))
            clean=pre+enc('<answer>')+enc(y)+enc('</answer>')
            if clean!=ids:
                yield dict(name=name,ids=clean,short=start,length=len(enc(y)),segmented=True)
            else:info.update(short=start,length=len(enc(y)),segmented=False)
        yield info
