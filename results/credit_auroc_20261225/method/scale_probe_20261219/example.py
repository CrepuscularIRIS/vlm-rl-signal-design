from panel import *
from tokenizers import Tokenizer
import hashlib, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
u='P2:mme:mme_22430'
item=next(x for x in json.load(open(src.parent/'signal_search_within_20261210/panel.json')) if x['uid']==u and x['rep']==5)
f=src.parent/'soft_anchor_s2_independent_20261208'/'traces'/item['file']
assert hashlib.sha256(f.read_bytes()).hexdigest()==item['trace_sha']
a=json.load(gzip.open(f))[5];assert a['rep']==5 and a['Y']==1
tok=Tokenizer.from_file(str(next(src.parent.glob('history_conditioned_credit_*/acquisition_ranking_audit/inputs/tokenizer.json'))))
text=[tok.decode(ids,skip_special_tokens=False) for ids,yes in a['segments'] if yes]
r=next(x for x in map(json.loads,open(src.parents[1]/'verified-visual-reward-shaping/point_box_annotation_20261124/batch/local_source_resolution.jsonl')) if x['uid']==u)
img=Path(r['exact_path']);assert hashlib.sha256(img.read_bytes()).hexdigest()==r['source_sha256']
im=Image.open(img);assert list(im.size)==a['boxes'][0][2:]
e=pd.read_csv('align_events.csv').query('uid==@u and rep==5')
assert set(e.family)=={r['source_sha256']}
v=np.exp([e.origin.iloc[0],e.pre.iloc[0],*e.post])
Path('case.json').write_text(json.dumps(dict(uid=u,rep=5,trace=item,image=r,history=text,boxes=a['boxes'],scores=v.tolist()),indent=2))
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':11,'text.color':'#153450'})
fig=plt.figure(figsize=(11.5,5.6),facecolor='#f6f8fa')
fig.text(.05,.915,'首裁以后，模型有没有纠正最初的判断？',fontsize=17,weight='bold')
fig.text(.05,.854,'B16   /   MME 22430   /   路径 5      模型比较水域大小，最终提交 A，按原判答对。',color='#4b6575')
for k,(box,lab) in enumerate(zip(a['boxes'],['原图','第 1 刀 · 看左下区域','第 2 刀 · 放大同一水域','第 3 刀 · 转向中部偏右'])):
 ax=fig.add_axes([.045+k*.238,.475,.212,.31]);pic=im.crop(box);pic.thumbnail((620,440));ax.imshow(pic);ax.axis('off')
 fig.text(.151+k*.238,.423,lab,ha='center',fontsize=11)
ax=fig.add_axes([.078,.14,.485,.228])
ax.plot(v,marker='o',lw=2.3,color='#006c77');ax.set_xticks([]);ax.set_ylim(0,1.21);ax.set_xlim(-.19,3.22)
ax.spines[:].set_visible(False);ax.set_yticks([0,.5,1]);ax.grid(axis='y',color='#e5ebed')
for j,val in enumerate(v): ax.text(j,val+.099,f'{val:.3f}',color='#006c77',ha='center',weight='bold')
fig.text(.078,.075,'旧版 Gold · 含答案包装的 token 概率几何均值',fontsize=10,color='#52697a')
fig.text(.61,.308,f'相对原图    {v[3]-v[0]:+.3f}',color='#a34e18',weight='bold',fontsize=14)
fig.text(.61,.233,f'相对首裁    {v[3]-v[1]:+.3f}',color='#006c77',weight='bold',fontsize=14)
fig.text(.61,.143,'第三刀前后，禁裁重答从 0/4 到 4/4。',fontsize=11)
fig.text(.61,.077,'图片依原图坐标展示，显示尺寸经缩放。',fontsize=10,color='#52697a')
fig.savefig('case.png',dpi=112)
