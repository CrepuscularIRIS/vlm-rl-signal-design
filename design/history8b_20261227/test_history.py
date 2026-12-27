import csv,math,sys
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime/formal_v1/code_grpo'))
from lowres_credit import route,read_history
def test_history():
    images=[Image.new('RGB',(64,64)) for _ in range(4)]
    for p in images:p.putpixel((3,3),(255,0,0))
    req=[([0]*k,[0]*(k+1),images[:k+1],k,{},0) for k in range(4)]
    row=dict(indices_hd=list(range(4)),gold=[.5,.5,.5,.9],lowres=dict(second=3,ld=.3))
    seen=[]
    def read(batch):
        out=[]
        for _,_,im,k,_,_ in batch:
            only,=[j for j,p in enumerate(im) if p.tobytes()!=images[j].tobytes()]
            assert k in (2,3) and only in (1,2)
            seen.append((k,only));p=.45 if k==2 else .72 if only==2 else .75
            out.append((p,math.log(p)))
        return out
    assert read_history([row],req,read)==4 and len(set(seen))==4
    g=row['gold']
    inc,info=route(g,list(map(math.log,g)),row['lowres'],[60,50,70],-.7,.25)
    assert info['receiver']==2 and info['actual_rho']==pytest.approx(.0625)
    assert info['requested_mass']==pytest.approx(.3*.7*70)
    assert inc[0]==0
    with pytest.raises(ArithmeticError):read_history([row],req,lambda batch:[None]*4)
def test_guard_and_tie():
    g=[.2,.2,.2,.9];ld=dict(second=3,ld=.1,hist_log=[[0.,-6.]]*2)
    with pytest.raises(AssertionError):route(g,list(map(math.log,g)),ld,[30,5,70],-.8,.25)
    a,t=route(g,list(map(math.log,g)),ld,[30,35,70],-.8,.25)
    assert a[0]==0 and t['receiver']==2
    ld['hist_log']=[]
    with pytest.raises(AssertionError):route(g,list(map(math.log,g)),ld,[30,35,70],-.8,.25)
