import sys,pytest,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'runtime/formal_v1/code_grpo'))
from equal_mass import immediate_delta

@pytest.mark.parametrize('base',[-2.,-0.8,0.,0.8,2.])
@pytest.mark.parametrize('weight',[0.,.125,1.])
def test_pair_identity(base,weight):
    for a,b in [(1,8),(60,60),(94,60),(4,1),(73,70)]:
        x=immediate_delta(base,weight,a,b)
        assert math.isclose(x*b,.3*abs(base)*weight*(.25*a+.75*b))
        assert (base+x)*base>=0
        if base!=0 and weight==1 and a>b:assert x>.30*abs(base)
def test_no_silent_clipping():
    with pytest.raises(ArithmeticError):immediate_delta(-.8,1,15,1)
    for args in [(0,1,0,1),(1,1,1,0),(1,float('nan'),3,4),(float('inf'),1,3,2)]:
        with pytest.raises(ValueError):immediate_delta(*args)
