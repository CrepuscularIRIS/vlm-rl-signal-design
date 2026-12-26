"""Assemble fixed requests without generating, re-tokenizing or using outcomes."""
def variants(rows):
    assert len(rows)==8
    for donor in [None,0,1]:
        for r in rows:
            p=r if donor is None else rows[donor]
            a,b=min(r['b']),max(r['b'])
            pre=p['req'][:min(p['b'])]
            assert max(p['c'])<len(pre) and r['req'][a]==15
            assert r['b']==sorted(set(r['b']))
            assert pre[-1] in (508,8899) and r['req'][a-1] in (508,8899)
            req=pre+r['req'][a:b+1]
            idx=[k-a+len(pre) for k in r['b']]
            starts=[k for k in idx if k-1 not in idx]
            assert len(starts)==4 and min(idx)>0
            assert all(req[k-1]==11 or req[k-2]==11 for k in starts[1:])
            assert [req[k] for k in idx]==[r['req'][k] for k in r['b']]
            yield req,idx,starts
    for r in rows:
        # Canonical decimal rendering within the same host. No rounding.
        p=rows[0]
        req=p['req'][:min(p['b'])]
        starts=[];idx=[]
        for k in r['b']:
            if k-1 in r['b']:continue
            if starts:req.extend([11,220])
            starts.append(len(req))
            j=k
            while j+1 in r['b']:j+=1
            n=r['req'][k:j+1]
            assert n[0] in (15,16) and (len(n)==1 or n[1]==13) and len(n)<=5
            assert all(15<=v<=24 for v in n[2:])
            digits=[n[0],13]+n[2:]+[15]*(3-len(n[2:]))
            assert len(digits)==5
            idx.extend(range(len(req),len(req)+5));req.extend(digits)
        yield req,idx,starts
