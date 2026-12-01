"""4 roots × 2 natural suffixes. Y only, shared root loss once, nominal 8 slots."""
import copy,hashlib,json,os
from collections import defaultdict,Counter
from pathlib import Path
import torch
R,K=4,2

def enabled(n):
    if os.getenv('CAPTION_TREE_CREDIT')!='1' or n==1: return False
    assert n==R*K
    return True

def first_active(states):
    assert len(states)%(R*K)==0
    return list(range(0,len(states),K))

def clone_state(s):
    # Image buffers immutable; every mutable container independently cloned.
    z=copy.copy(s);env=copy.copy(s['env'])
    for k in ('boxes','images','available'):setattr(env,k,list(getattr(env,k)))
    z['env']=env
    for k in ('ids','images'):z[k]=list(s[k])
    for k in ('segments','grid','rlp','audit_turns','receipt_spans'):
        if k in s:z[k]=copy.deepcopy(s[k])
    return z

def branch_after_first(states,next_active):
    active=set(next_active);out=[]
    assert all(i%K==0 for i in active)
    for i in first_active(states):
        root=states[i];slot=i%(R*K);segments=root['segments']
        assert segments and segments[0][1] and segments[0][0]
        h=hashlib.sha256(json.dumps([root['ids'],root['grid'],root['env'].boxes],separators=(',',':')).encode()).hexdigest()
        root['tree']=dict(slot=slot,root=slot//K,prefix=h,first_tokens=len(segments[0][0]),placeholder=False,expanded=i in active)
        sibling=clone_state(root);sibling['tree']=dict(root['tree'],slot=slot+1,placeholder=i not in active)
        sibling['proc_tokens']=0 # first draw counted once, suffix accounting from here
        states[i+1]=sibling
        if i in active:out.extend((i,i+1))
    return out

def standardized(values):
    """Population-normalized binary returns with a fixed 0.25 scale floor."""
    if len(values) < 2:
        return [0.0] * len(values)
    scores = torch.as_tensor(values, dtype=torch.float32)
    return ((scores - scores.mean()) / scores.std(unbiased=False).clamp_min(0.25)).tolist()



def allocate(mask, rewards, uids, meta, suffix_scope="siblings"):
    """Produce nominal-8-scaled per-row sequence-mean advantages and dedup mask.

    Actor averages over nominal rows (including excluded placeholders as zero), so
    adv=row_len*8*target_coeff exactly once per token; target per root/segment is
    Root GRPO/(valid_roots*n_root) and sibling GRPO/(valid_roots*m*n_suffix).
    """
    if suffix_scope not in ("siblings", "question"):
        raise ValueError(f"unknown suffix scope: {suffix_scope}")
    assert mask.ndim==2 and len(rewards)==len(uids)==len(meta)==len(mask)
    outmask=mask.clone();adv=torch.zeros_like(mask,dtype=torch.float32);groups=defaultdict(list)
    for i,u in enumerate(uids):groups[str(u)].append(i)
    counts=Counter();details=[]
    for uid,ii in groups.items():
        assert len(ii)==8
        ii=sorted(ii,key=lambda i:meta[i]['slot']);assert [meta[i]['slot'] for i in ii]==list(range(8))
        valid=[[i for i in ii[r*K:(r+1)*K] if bool(mask[i].any()) and not meta[i]['placeholder']] for r in range(R)]
        values=[sum(float(rewards[i]) for i in jj)/len(jj) if jj else None for jj in valid]
        assert all(float(rewards[i]) in (0.,1.) for i in ii)
        group_y=[float(rewards[i]) for jj in valid for i in jj];mixed=len(set(group_y))==2
        counts['groups']+=1;counts['mixed_groups']+=mixed
        admitted = [r for r, jj in enumerate(valid) if jj]
        root_adv = dict(zip(admitted, standardized([values[r] for r in admitted])))
        suffix_rows = [i for jj in valid for i in jj if mask[i, int(meta[i]["first_tokens"]):].any()]
        question_adv = {}
        if suffix_scope == "question":
            question_adv = dict(zip(suffix_rows, standardized([float(rewards[i]) for i in suffix_rows])))
        for r,jj in enumerate(valid):
            pair=ii[r*K:(r+1)*K];m0,m1=(meta[i] for i in pair)
            assert m0['root']==m1['root']==r and m0['prefix']==m1['prefix'] and m0['first_tokens']==m1['first_tokens']
            assert not m0['placeholder'] and m1['placeholder']==(not m0['expanded'])
            assert not m1['placeholder'] or not bool(mask[pair[1]].any())
            n=int(m0['first_tokens']);assert 0<n<=mask.shape[1]
            counts['eligible_roots']+=bool(jj);counts['mixed_roots']+=len({float(rewards[i]) for i in jj})==2
            ar = root_adv.get(r, 0.)
            suffix_adv = dict(zip(jj, standardized([float(rewards[i]) for i in jj])))
            for i in pair:
                if i not in jj:
                    assert not bool(mask[i].any());continue
                assert bool(mask[i,:n].all())
                owner=i==jj[0];slen=int(mask[i,n:].sum())
                if not owner:outmask[i,:n]=0
                rowlen=int(outmask[i].sum())
                a=suffix_adv[i] if suffix_scope == "siblings" else question_adv.get(i, 0.0)
                if owner:adv[i,:n]=ar*rowlen*8/(len(admitted)*n)
                if slen:adv[i,n:][outmask[i,n:].bool()]=a*rowlen*8/(len(admitted)*len(jj)*slen)
                counts['root_tokens']+=n if owner else 0;counts['suffix_tokens']+=slen
                counts['root_nonzero_tokens']+=n if owner and ar else 0;counts['suffix_nonzero_tokens']+=slen if a else 0
                details.append(dict(uid=uid,slot=meta[i]['slot'],root=r,root_owner=owner,root_adv=ar,suffix_adv=a,suffix_tokens=slen,row_tokens=rowlen,Y=float(rewards[i]),prefix=meta[i]['prefix'],views=meta[i].get('views',[])))
    assert not bool((outmask.bool()&~mask.bool()).any())
    assert not bool(adv[~outmask.bool()].any()) and bool(torch.isfinite(adv).all())
    counts['changed_tokens']=int(((adv!=0)&outmask.bool()).sum());counts['original_policy_tokens']=int(mask.sum());counts['dedup_policy_tokens']=int(outmask.sum());counts['duplicated_policy_tokens_removed']=int(mask.sum()-outmask.sum());counts['placeholder_rows']=sum(m['placeholder'] for m in meta)
    return adv,outmask,dict(counts),details

def apply_live(data,mm,scores,excluded):
    assert all('caption_tree' in x for x in mm)
    uids=[str(u) for u in data.non_tensor_batch['uid']];meta=[x['caption_tree'] for x in mm]
    call=getattr(apply_live,'_call',0);expected=(Path(os.environ['SHADOW_PASS_ORDER'])/'pass1_uids.txt').read_text().splitlines()[call*256:(call+1)*256]
    actual={}
    for uid,m in zip(uids,mm):
        assert actual.setdefault(uid,m['caption_qid'])==m['caption_qid']
    assert Counter(expected)==Counter(actual.values())
    mask=data.batch['response_mask'];assert all(bool(mask[i].any())!=bool(excluded[i]) for i in range(len(mm)))
    scope=os.environ["CC_SUFFIX_SCOPE"]
    adv,modified,counts,details=allocate(mask,scores,uids,meta,scope)
    data.batch['response_mask']=modified;data.batch['advantages']=data.batch['returns']=adv
    D=Path(os.environ['SHADOW_EVIDENCE']);f=D/'live_credit.jsonl'
    with f.open('a') as fp:fp.write(json.dumps(dict(step=call+1,suffix_scope=scope,funnel=counts))+'\n')
    with (D/f'tree_credit_step{call+1:02d}.jsonl').open('x') as fp:
        for row in details:fp.write(json.dumps(row)+'\n')
    if call==0:torch.save(dict(mask=mask.cpu(),outmask=modified.cpu(),advantages=adv.cpu(),scores=scores,uids=uids,meta=meta),D/'first_tree_credit.pt')
    apply_live._call=call+1
    print('[tree-credit]',call+1,counts,flush=True)
