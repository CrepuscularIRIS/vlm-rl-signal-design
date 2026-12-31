"""Regression tests on exact token IDs for the action-only mask, independent of a GPU."""
import sys,json
from pathlib import Path
import pytest
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'runtime/formal_v1/code_grpo'), str(ROOT.parents[2]/'publications/vlm-caption-trajectories/code/reference')]
from fw_layout import window
from g0 import grounding_span
import caption_v51 as proto
class Adapter:
    raw=Tokenizer.from_file(str(ROOT.parent/'history_conditioned_credit_20261209/acquisition_ranking_audit/inputs/tokenizer.json'))
    def convert_ids_to_tokens(self, ids):
        return [self.raw.id_to_token(i) for i in ids]
tok=Adapter()

@pytest.mark.parametrize('step,source',[(1,'original_image'),(2,'original_image'),(3,'observation_1'),(2,'observation_2')])
def test_fields(step,source):
    obj=dict(source=source,bbox_2d=[.1,.45,.35,.65])
    if step!=2: obj=dict(reversed(list(obj.items())))
    text=f'<think>\nStep {step} | locate\nObservation_1 original_image 12 中文 test.\n</think>\n<grounding>{json.dumps(obj)}</grounding>'
    parsed=proto.parse_step(text)
    ids=tok.raw.encode(text+'<|im_end|>',add_special_tokens=False).ids
    offset=91
    span=grounding_span(tok.convert_ids_to_tokens(ids),parsed,offset)
    if source=='observation_2':
        with pytest.raises(ValueError,match='source not available'):
            window(tok,ids,offset,step,parsed,span)
        return
    v=window(tok,ids,offset,step,parsed,span)
    decode=lambda ix:tok.raw.decode([ids[i-offset] for i in ix],skip_special_tokens=False)
    assert decode(v['caption']).strip().startswith('Observation_1') and decode(v['source'])==(source if step>1 else '')
    assert decode(v['box'])=='0.10.450.350.65'
    assert v['ids']==[ids[i-offset] for i in sorted(v['caption']+v['source']+v['box'])]
    assert not set(v['source'])&set(v['box'])

