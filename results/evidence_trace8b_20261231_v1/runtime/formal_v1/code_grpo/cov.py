"""Within-trajectory redistribution over delivered grounding interiors."""
from fractions import Fraction
from math import fsum


def novelty(boxes):
    """Exact area of the new rectangle outside all earlier crops (exclude overview)."""
    past = []
    result = []
    for x, y, X, Y in boxes:
        assert all(int(v) == v for v in (x,y,X,Y)) and x<X and y<Y
        x,y,X,Y = map(int,(x,y,X,Y))
        clips = [(max(x,a), max(y,b), min(X,c), min(Y,d)) for a,b,c,d in past
                 if max(x,a)<min(X,c) and max(y,b)<min(Y,d)]
        edges = sorted({x,X} | {u for a,b,c,d in clips for u in (a,c)})
        covered = 0
        for left,right in zip(edges,edges[1:]):
            end = y
            for bottom,top in sorted((b,d) for a,b,c,d in clips if a<=left and right<=c):
                covered += (right-left)*max(0,top-max(bottom,end))
                end = max(end,top)
        area = (X-x)*(Y-y)
        result.append(Fraction(area-covered,area))
        past.append((x,y,X,Y))
    return result


def rates(values, widths):
    assert len(values)==len(widths) and all(w>0 for w in widths)
    result = [0.] * len(values)
    active = [k for k,v in enumerate(values) if v>0]
    if len(active)<2:
        return result
    # Twice the normalized midrank, minus one (ties get their shared midrank).
    rank = [(sum(values[j]<values[k] for j in active)-sum(values[j]>values[k] for j in active))
            /len(active) for k in active]
    center = fsum(r*widths[k] for k,r in zip(active,rank))/sum(widths[k] for k in active)
    for k,r in zip(active,rank):
        result[k] = r-center
    assert abs(fsum(w*d for w,d in zip(widths,result)))<1e-8
    return result


def apply_row(row, mask, spans, boxes, stock):
    values = novelty(boxes)
    weights = rates(values, [b-a for a,b in spans])
    shifts = []
    prev = 0
    for (a,b),d in zip(spans,weights):
        assert prev<=a<b<=row.numel() and mask[a:b].all() and (row[a:b]==stock).all()
        val = stock + .4*abs(stock)*d
        assert stock==0 or val*stock>0
        row[a:b] = val
        shifts.append((float(row[a])-stock)*(b-a))
        prev = b
    denom = max(1,sum(b-a for a,b in spans))
    residual = fsum(shifts)/denom
    assert abs(residual)<1e-6
    return dict(novelty=list(map(float,values)),centered_rank=weights,conservation_residual=residual)
