"""Allocation for a fixed-history diagnostic only. Does not use Y or change actions."""
import numpy as np

def choose(p_continue,observed_continue,budget=38,extra=4):
    e=np.asarray(p_continue,dtype=float)
    c=np.asarray(observed_continue)
    if e.ndim!=1 or c.ndim!=2 or len(e)!=len(c) or not c.shape[1]:
        raise ValueError("one vector of actions per history required")
    if not np.all((e>=0)&(e<=1)) or not np.isin(c,[0,1]).all():
        raise ValueError("invalid probabilities or non-binary actions")
    if not isinstance(extra,int) or extra<=0 or not isinstance(budget,int) or budget<0:
        raise ValueError("invalid sample counts")
    missing_continue=c.sum(1)==0
    missing_stop=c.sum(1)==c.shape[1]
    prob=np.where(missing_continue,1-(1-e)**extra,np.where(missing_stop,1-e**extra,0))
    candidates=np.flatnonzero(prob>0)
    order=candidates[np.argsort(-prob[candidates],kind='stable')[:budget]]
    return order,prob[order]
