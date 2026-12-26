from pathlib import Path
import os,json
from transformers import AutoProcessor
from PIL import Image
P=Path('DATA_ROOT/icml-checkpoint-backups/20261201_table_a/Qwen3-VL-4B-Instruct')
def processor():
    p=AutoProcessor.from_pretrained(P,local_files_only=True)
    p.tokenizer.padding_side='left'
    if not p.chat_template:p.chat_template=json.load(open(P/'chat_template.json'))['chat_template']
    return p
def encode(p,rows):
    texts=[];images=[]
    for row in rows:
        c=[]
        for x in row['parts']:
            if x.startswith('views/') and x.endswith('.png'):
                c.append(dict(type='image'))
                images.append(Image.open(x).convert('RGB'))
            else:c.append(dict(type='text',text=x))
        texts.append(p.apply_chat_template([dict(role='user',content=c)],tokenize=False,add_generation_prompt=True))
    out=p(text=texts,images=images,return_tensors='pt',padding=True,do_resize=False)
    assert (out.input_ids==151655).sum().item()==sum(a.width*a.height//1024 for a in images)
    return out
if __name__=='__main__':
    p=processor()
    print(p.__class__,p.tokenizer.encode('A',add_special_tokens=False))
    print(encode(p,[dict(parts=['views/0o.png','views/0r.png','hello']),dict(parts=['views/0c.png','test'])]).input_ids.shape)
