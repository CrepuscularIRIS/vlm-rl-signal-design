import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
E=ROOT/'ideaspark_run/condition-continue-credit/behavior_testbed/next_action_20261222/expand152'
sys.path.insert(0,str(E))
from replay_bank import *
def project(t,ims):
 atom='<|vision_start|><|image_pad|><|vision_end|>'
 seg=t.split(atom)
 assert len(seg)==len(ims)+1 and len(ims) in [2,3]
 return seg[0]+atom+''.join(seg[1:-1])+atom+seg[-1],[ims[0],ims[-1]]
out=Path(__file__).resolve().parent
