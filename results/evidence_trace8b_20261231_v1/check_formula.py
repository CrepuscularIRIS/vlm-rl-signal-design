from pathlib import Path
import sys, math
sys.path.insert(0,str(Path(__file__).parent/'runtime/formal_v1/code_grpo'))
from path_credit import evidence_trace
v,c=evidence_trace([.1,.1,.1,.3],[.1,.1,.1])
assert all(math.isclose(a,b) for a,b in zip(v,[0,0,.2]))
assert all(math.isclose(a,b) for a,b in zip(c,[.128/2.44,.16/1.8,.2]))
assert evidence_trace([.1,.5],[.6])==([0.],[0.])
print('evidence and echo OK',c)
