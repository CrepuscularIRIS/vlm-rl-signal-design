"""Offline reference for Action-Only. No runner imports or model updates."""
import math,re

def field_credit(z, n_box, n_source, turn, budget=20):
    """Return additional per-token coefficients only, without touching base."""
    if not (math.isfinite(z) and n_box>0 and n_source>=0 and turn>=1
            and (turn==1)==(n_source==0) and budget>0):
        raise ValueError('invalid action layout')
    return z*min(1.,budget/n_box), z if n_source else 0.

def rms_control(values,eps=1.e-6):
    """Separate offline control for small-variance amplification."""
    if not values:return []
    if not all(math.isfinite(x) for x in values):raise ValueError('nonfinite')
    if max(values)==min(values):return [0.]*len(values)
    scale=math.sqrt(math.fsum(x*x for x in values)/len(values))+eps
    return [0. if abs(x)<=4*math.ulp(1.) else min(5.,max(-5.,x/scale)) for x in values]

def length_receipt(sampled, text, finish_reason, turn):
    """Call before length check, with original sampled ids and decoded text.
    Markers are diagnostic only. Keep exact failed ids in local receipts.
    """
    markers=('</think>','<grounding>','"source"','"bbox_2d"','</grounding>','<answer>','</answer>')
    pos={m:text.find(m) for m in markers}
    nums=re.findall(r'[0-9]+',text)
    result=dict(turn=turn,finish=finish_reason,n=len(sampled),offsets=pos,
                longest_digits=max(map(len,nums),default=0))
    if finish_reason=='length':result['truncated_ids']=list(sampled)
    return result
