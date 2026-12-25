"""Render the shared 128-question panel. Python, pandas, matplotlib."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib import rcParams
rcParams['font.family']='DejaVu Sans'
D=Path(__file__).resolve().parent
s=pd.read_csv(D/'scores.csv')
s=s[(s.panel=='shared128')&(s.bench=='all')].set_index(['model','mode'])
fig,ax=plt.subplots(figsize=(13.0,5.75))
fig.subplots_adjust(left=.01,bottom=.02,right=.99,top=.99)
ax.set_xlim(0,13);ax.set_ylim(0,6.8);ax.axis('off')
ink='#172c44';muted='#4a6274';green='#006255';red='#a14227'
def t(x,y,label,size=11,weight='normal',color=ink,ha='left'):
 ax.text(x,y,label,fontsize=size,ha=ha,va='center',color=color,fontweight=weight)
t(.28,6.4,'B5   /   Four history conditions on the same 128 questions',19,'bold')
t(.28,5.95,'Each model continues from the same two crops. Every condition retains the original image and the latest crop and box.',11,color=muted)
t(.28,5.10,'Frozen model',12,'bold')
modes=['full','full_mask','latest','latest_mask']
for j,(lab,sub) in enumerate([('Full','All crops, all boxes'),('Full · mask','All crops, latest box'),('Latest','Latest crop, all boxes'),('Latest · mask','Latest crop and box')]):
 x=3.9+j*2.48
 t(x,5.36,lab,13,'bold',ha='center')
 t(x,5.01,sub,10,color=muted,ha='center')
for i,(model,label) in enumerate([('Q4sft','Qwen3-VL 4B'),('Q8sft','Qwen3-VL 8B'),('I4sft','InternVL3.5 4B*'),('I8sft','InternVL3.5 8B'),('glm-5.4','GLM-5.4 API')]):
 y=4.42-i*.81
 t(.28,y,label,12,'bold')
 for j,mode in enumerate(modes):
    x=3.9+j*2.48
    row=s.loc[(model,mode)]
    diff=int(row.correct-s.loc[(model,'full')].correct)
    color,bg=(muted,'#f0f3f7') if not diff else (green,'#dff3ee') if diff>0 else (red,'#fbece6')
    ax.add_patch(Rectangle((x-1.21,y-.37),2.42,.74,color=bg,linewidth=0))
    t(x,y+.13,f'{row.pct:.1f}%    ·    {Decimal(str(row.mean_crops)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP)}' ,12,'bold',ink,'center')
    t(x,y-.18,f'{int(row.correct)}/128 correct' if j==0 else f'{diff:+d} correct vs Full',10,'normal',color,'center')
t(.28,.62,'Strict accuracy (%)  ·  Mean crops including the fixed first two. Colors show direction only. Invalid responses count as incorrect.',10,color=muted)
t(.28,.27,'* InternVL3.5 4B used an earlier SFT dataset. This panel does not measure a model-size effect or full-benchmark performance.',10,color=muted)
fig.savefig(D/'scores.png',dpi=150)
