from project import *
s=(E/'sft_reader.py').read_text().replace('from replay_bank import *','from project import *').replace("D/'reads'","outdir/'reads'").replace("anchors=panel","anchors=panel\noutdir=out")
s=s.replace("yield h,b,dict(prompt=b['text'],multi_modal_data={'image':e.images})","""text,images=project(b['text'],e.images)
        yield h,b,dict(prompt=text,multi_modal_data={'image':images})""").replace('max_num_seqs=32','max_num_seqs=96').replace('max_num_batched_tokens=8192','max_num_batched_tokens=24576').replace('islice(stream1,8)','islice(stream1,24)')
(out/'sft_reader.py').write_text(s)
import itertools
from sft_reader import stream
bank=json.loads((E/'bank.json').read_text())
print(len(bank))
for h,b,req in itertools.islice(stream(bank,0),8):
 assert req['prompt'].count('<|image_pad|>')==len(req['multi_modal_data']['image'])==2
print('ok')
