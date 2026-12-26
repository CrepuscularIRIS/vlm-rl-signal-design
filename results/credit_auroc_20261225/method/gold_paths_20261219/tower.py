import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False,'text.color':'#16324a'})
s=pd.read_csv('three_arm_steps.csv').query("arm=='SG51' and uid=='treebench:138'")
f=plt.figure(figsize=(11.6,6.15),facecolor='#f6f8fb')
f.text(.045,.918,'同一组回图，第二刀后两种读法走向相反',size=18,weight='bold')
f.text(.045,.862,'TreeBench 138    /    SG51    /    从右往左数，哪座输电塔最高？参考答案 B（第二座）。',size=11)
a=f.add_axes([.08,.28,.425,.465])
a.spines[:].set_visible(False)
a.grid(axis='y',color='#d6e2e6')
a.set_ylim(-.065,.86);a.set_xlim(-.17,2.25);a.set_xticks([0,1,2],['原图','第一刀后','第二刀后']);a.set_yticks([0,.2,.4,.6,.8]);a.tick_params(length=0,pad=6,colors='#466078')
for key,name,color,ls,off in [('raw','原文','#006e73','-',-.083),('neutral','中性','#bf551a','--',.055)]:
 a.plot(s.k,s[key],ls,color=color,lw=2.6,marker='o',ms=6)
 for k,y in zip(s.k,s[key]):
  if not k and key=='neutral':continue
  a.text(k,y+(off if k!=2 or key=='neutral' else .045),f'{y:.4f}',color=color,ha='center',size=11,weight='bold')
f.text(.055,.781,'原文 Gold',color='#006e73',weight='bold')
f.text(.165,.781,'中性 Gold',color='#bf551a',weight='bold')
for i,y in enumerate([.55,.253],1):
 im=Image.open(f'../premise_audit_20261219/treebench_138_SG51_{i}.png')
 ax=f.add_axes([.55,y,.412,.238]);ax.imshow(im);ax.axis('off')
 f.text(.555,y-.041,['第一刀回图','第二刀回图，右侧的塔已不在新框内'][i-1],color='#435f76',size=10)
f.text(.045,.112,'第二刀请求已写入“最右边最高”。原轨迹提交 A。同图强制重答，原文 0/4，中性 2/4。',size=12,weight='bold')
f.text(.045,.052,'有一次中性重答仍称最右边最高，却选了 B。答对选项不能保证读对事实。两种读分都保留此前全部回图。',size=10,color='#466078')
f.savefig('tower.png',dpi=114)
