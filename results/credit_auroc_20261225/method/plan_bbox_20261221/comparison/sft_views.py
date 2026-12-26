from baseline import *
from PIL import Image,ImageDraw,ImageFont
import csv
mode=sys.argv[1]
assert mode in ('ref','exec')
if mode=='exec':assert (O/'instance.lock').exists()
out=L/mode
out.mkdir(exist_ok=True)
def fit(canvas,img,rect):
 im=img.copy(); im.thumbnail((rect[2],rect[3]))
 canvas.paste(im,(rect[0]+(rect[2]-im.width)//2,rect[1]+(rect[3]-im.height)//2))
for i,u in enumerate(sample):
 if i%8==0: canvas=Image.new('RGB',(1260,1000),'#edf2f4')
 h=fam(u); f=Path(ps[h]);assert sha(f.read_bytes())==h
 src=Image.open(f).convert('RGB')
 assert list(src.size)==panel[u]['size']
 r=db['SFT'][u];a=dict(b=r['boxes_abs'],sizes=r['presented_images']);assert list(present(src).size)==a['sizes'][0]
 b=panel[u]['refs'][0] if mode=='ref' else a['b'][0]
 orig=present(src); ret=present(src.crop(b))
 if mode=='exec':assert list(ret.size)==a['sizes'][1]
 v=[round(c*orig.size[j%2]/src.size[j%2]) for j,c in enumerate(b)]
 draw=ImageDraw.Draw(orig)
 for offset,color in [(9,'black'),(6,'#ffda00')]:
  draw.rectangle([x+(-offset if j<2 else offset) for j,x in enumerate(v)],outline=color,width=4)
 x=(i%2)*630;y=(i%8//2)*250
 fit(canvas,orig,[x+31,y+3,335,243]);fit(canvas,ret,[x+370,y+3,255,243])
 draw=ImageDraw.Draw(canvas)
 draw.text((x+2,y+8),str(i+1),fill='black',font=ImageFont.truetype('DejaVuSans-Bold.ttf',18))
 draw.line((x,y,x+629,y),fill='#778899')
 if i%8==7:canvas.save(out/f'{i//8}.jpg',quality=93)
