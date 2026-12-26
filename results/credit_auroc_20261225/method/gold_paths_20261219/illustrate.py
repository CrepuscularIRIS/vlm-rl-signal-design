from paths import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.unicode_minus':False})
paths=json.load(open('../premise_audit_20261219/paths.json'))
imgs={x['uid']:paths[x['sha']] for x in json.load(gzip.open(B/'panel.json.gz'))}
t=pd.read_csv('B16.csv.gz');cap=json.load(open('captions.json'))
def show(u,reps,title,left,right,name):
 im=Image.open(imgs[u]).convert('RGB')
 fig=plt.figure(figsize=(12,7.6),facecolor='#f5f7fa');gs=fig.add_gridspec(3,2,height_ratios=[.18,1.07,1],left=.07,right=.97,wspace=.19,bottom=.085,top=.91,hspace=.28)
 fig.text(.055,.944,title,weight='bold',fontsize=17,color='#132f47')
 fig.text(.055,.899,'B16  /  '+u+'      同题共享首裁，以下为自然后缀。数字在回图后读取，末轮提交文字尚未产生。',fontsize=10,color='#546478')
 for j,rep in enumerate(reps):
  a=t[(t.uid==u)&(t.rep==rep)].iloc[0];q=cap[u+'/'+str(rep)]
  n=int(a.n);ax=fig.add_subplot(gs[1,j])
  ax.set_title([left,right][j],fontsize=12,color='#152d48',pad=10)
  ax.set_ylim(-.04,1.12);ax.set_xlim(-.16,n+.16);ax.set_yticks([0,.25,.5,.75,1]);ax.set_xticks(range(n+1),['原图']+[f'第 {k} 刀' for k in range(1,n+1)])
  ax.grid(axis='y',color='#e2e8ee');ax.spines[:].set_visible(False);ax.tick_params(length=0,colors='#4e5f70',pad=6)
  for i,(key,col) in enumerate([('r','#1460a2'),('m','#c35321')]):
   v=[a[key+str(k)] for k in range(n+1)]
   ax.plot(v,marker=['o','s'][i],ls=['-','--'][i],color=col,lw=2.1,ms=5)
   for k,y in enumerate(v):
    if i==1 and not k:continue
    other=a[('m' if i==0 else 'r')+str(k)]
    up=not k or y>other or y==other and i==0
    ax.annotate(f'{y:.2f}',(k,y),xytext=(0,7 if up else -13),textcoords='offset points',ha='center',color=col,fontsize=9)
  gs2=gs[2,j].subgridspec(1,n,wspace=.06)
  for i,b in enumerate(q['boxes']):
   aa=fig.add_subplot(gs2[0,i]);aa.imshow(im.crop(b));aa.set_title(f'第 {i+1} 刀',fontsize=10,color='#41546b');aa.axis('off')
 fig.text(.064,.04,'蓝色实线   原文 Gold',color='#1460a2');fig.text(.245,.04,'橙色虚线   中性 Gold',color='#c35321')
 fig.text(.95,.04,'按实际执行框从原图复原，展示尺寸适配版面',ha='right',fontsize=9,color='#536779')
 fig.savefig(name+'.png',dpi=145);plt.close(fig)
if __name__=='__main__':
 show('treebench:186',[1,2],'鱼袋后面挡住了什么？两条路径在第三刀分开','路径 1   继续查右侧灯泡，提交 C，错','路径 2   转查左下侧红衣人，提交 B，对','bag')
 show('hrbench_8k:631',[0,3],'哪两个地点在同一国家？分数轨迹相似，提交不同','路径 0   提交位置 1 和 2，错','路径 3   提交位置 1 和 3，对','map')
