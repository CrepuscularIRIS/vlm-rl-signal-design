"""Experiment 2: single auxiliary suffix, zero additional actor tokens."""
import math
from collections import defaultdict,Counter
import torch
def iou(a,b):
    a,b=list(map(float,a)),list(map(float,b))
    assert len(a)==len(b)==4 and all(map(math.isfinite,a+b))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1]);assert aa>0 and bb>0
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    return inter/(aa+bb-inter)
def apply_credit(stock,mask,uids,Y,excluded,records,coefficient=1.):
    assert coefficient in (0.,1.);mask=mask.bool();out=stock.clone();groups=defaultdict(list);funnel=Counter();delta=[0.]*len(Y)
    assert len(uids)==len(Y)==len(records)==len(excluded)==stock.shape[0]
    for i,u in enumerate(uids):
        r=records[i];groups[u].append(i)
        assert r['Y']==Y[i] and r['valid']==(not excluded[i] and bool(mask[i].any()))
        prev=0;covered=0
        for t,(a,b,k) in enumerate(r['spans']):
            assert k==t and prev<=a<=b<=mask.shape[1];prev=b
            if r['valid']:assert bool(mask[i,a:b].all());covered+=b-a
        assert covered==int(mask[i].sum())
    for uid,members in groups.items():
        valid=[i for i in members if records[i]['valid']]
        pairs=[i for i in members if records[i].get('pair') is not None]
        assert len(pairs)<=1,uid
        if len({Y[i] for i in valid})<2:
            funnel['pure_or_empty']+=1
            assert not pairs and not bool(stock[members].any());continue
        funnel['mixed_groups']+=1
        if not pairs:continue
        i=pairs[0];p=records[i]['pair'];funnel['candidate']+=1
        assert i in valid and len(records[i]['spans'])>=2
        if not (p['nat_second_delivered'] and p['alt_second_delivered']):funnel['missing_second_view']+=1;continue
        if not(p['nat_terminal_valid'] and p['alt_terminal_valid']):funnel['invalid_terminal']+=1;continue
        assert p['Y_nat']==Y[i] and p['Y_alt'] in (0,1)
        ov=iou(p['nat_box'],p['alt_box']);assert abs(ov-p['iou'])<1e-9
        funnel['dual_valid']+=1
        if ov>=.9:funnel['near_same_window']+=1;continue
        funnel['eligible']+=1
        if p['Y_nat']==p['Y_alt']:funnel['tied']+=1;continue
        funnel['natural_only_win' if p['Y_nat'] else 'auxiliary_only_win']+=1
        sigma=float(torch.tensor([Y[j] for j in valid],dtype=torch.float32).std());assert sigma>0
        a,b,_=records[i]['spans'][1]
        d=coefficient*(p['Y_nat']-p['Y_alt'])/(2*(sigma+1e-6));delta[i]=d
        out[i,a:b]+=d
        assert (out[i,a:b]>0).all() if Y[i] else (out[i,a:b]<0).all()
        funnel['changed_tokens']+=int(((stock[i,a:b]!=out[i,a:b])&mask[i,a:b]).sum())
    assert torch.equal(out[~mask],stock[~mask]) and torch.isfinite(out).all()
    assert funnel['changed_tokens']==int(((stock!=out)&mask).sum())
    return out,delta,dict(funnel)
