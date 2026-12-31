"""Frozen K8 readouts. Score saved histories only after the eight outcomes are known."""
from joint_credit import score_batch
from round_credit import annotate
from g0 import grounding_span


def snapshot(K,proc,st):
    _,req,length,grid=K.R.render_fast(st,proc)
    ids=iter(req['prompt_token_ids'])
    image_id=int(proc.image_token_id)
    sizes=iter(g[0]*g[1]*g[2]//proc.image_processor.merge_size**2 for g in grid)
    expanded=[]
    for token in ids:
        expanded.extend([token]*next(sizes) if token==image_id else [token])
    assert len(expanded)==length and next(sizes,None) is None
    return expanded,grid,list(st.images),st.env.crops


def describe(K,proc,st,tokens,parsed,case):
    pieces=proc.tokenizer.convert_ids_to_tokens(tokens)
    ground=grounding_span(pieces,parsed,0)
    span,reason=annotate(proc.tokenizer,tokens,parsed,0,str(case['answer']),case['question'])
    return dict(before=snapshot(K,proc,st),cap=parsed.get('caption') or '',hold=reason,
                ground_width=ground[1]-ground[0],caption_width=span[1]-span[0] if span else 0)


def measure(K,engine,proc,tracks,completed,case):
    # Conditional group statistics on this fixed-prefix panel, not training gradients.
    from statistics import stdev,mean
    ys=[r['Y'] for r in completed]
    mixed=min(ys)!=max(ys)
    if not mixed:
        return
    query=[]
    refs={}
    def index(state,cap):
        ids,grid,imgs,k=state
        key=(tuple(ids),tuple(id(im) for im in imgs),cap)
        if key not in refs:
            refs[key]=len(query)
            query.append((ids,grid,imgs,k,str(case['answer']).strip(),cap,K.CONTEXT))
        return refs[key]
    for steps in tracks.values():
        for r in steps:
            pre=r.pop('before')
            post=r.pop('after')
            r['indices']=[index(pre,''),index(post,''),index(pre,r.pop('cap'))]
    vals=[]
    for i in range(0,len(query),16):
        vals.extend(score_batch(engine,proc,query[i:i+16]))
    for draw in completed:
        steps=tracks[draw['draw']]
        assert len(steps)==len(draw['boxes'])
        for r in steps:
            start,end,read=(vals[i] for i in r.pop('indices'))
            r['gain']=None if start is None or end is None else end-start
            r['read_gain']=None if start is None or read is None else read-start
            if r['gain'] is None:
                r['hold']=r['hold'] or 'missing_gold'
            r['width']=r['ground_width']+r['caption_width']
        active=[r for r in steps if not r['hold']]
        mass=sum(r['width'] for r in active)
        a=(draw['Y']-mean(ys))/(stdev(ys)+1e-6)
        for r in steps:
            d=0 if r['hold'] else sum(s['width']*((r['gain']>s['gain'])-(r['gain']<s['gain'])) for s in active)/mass
            r.update(d=d,stock=a,change=abs(a)*d)
        draw['mechanism']=steps
