import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd,numpy as np
from matplotlib.colors import LinearSegmentedColormap,Normalize
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'text.color':'#15374E','axes.labelcolor':'#405770','xtick.color':'#405770','ytick.color':'#405770','pdf.fonttype':3})
cmap=LinearSegmentedColormap.from_list("auc",["#eab296","#f9f8f3","#b3deda","#248582","#08505e"])
norm=Normalize(.385,.845)
z=pd.read_csv('comparison.csv',index_col=[0,1])[['a51','ia51','da51','b51','ib51','db51']]
f,axes=plt.subplots(1,3,figsize=(14.8,6.5))
f.subplots_adjust(left=.147,right=.98,bottom=.22,top=.67,wspace=.09)
f.text(.045,.91,'后刀带来的答案变化，能否定位前刀的贡献？',fontsize=21,weight='bold')
f.text(.045,.833,'同一批 120 个选择题图族。每列上方是动作来源，下方是冻结读分模型。格内为留出动作 AUROC。',fontsize=12,color='#516780')
methods=['raw_gate','raw_positive','raw_odds','raw_entropy','raw_js','abs','punc']
labels=['现行前平后升','Gold 正增量','Gold 对数赔率差','答案熵下降','全分布 JS 散度','Gold 绝对变化','仅前刀 G(1−G)']
for j,(ax,k,title) in enumerate(zip(axes,['change','guide','direction'],['能否分辨换图有影响','能否分辨正收益（含平局）','帮助还是干扰（排除平局）'])):
    mat=z.loc[k].loc[methods].values
    ax.imshow(mat,norm=norm,cmap=cmap,aspect='auto')
    for i,row in enumerate(mat):
        for c,v in enumerate(row):
            ax.text(c,i,f'{v:.3f}',fontsize=10.5,ha='center',va='center',color='white' if v>.7 else '#112e45')
    ax.set_title(title,pad=36,fontsize=13.6,fontweight='bold')
    ax.set_xticks(range(6),['A51','I51','D51','B51','I51','D51'])
    ax.set_yticks(range(len(methods)),labels if not j else ['']*len(labels))
    ax.tick_params(axis='both',length=0,pad=8)
    ax.set_xticks(np.arange(.5,5,1),minor=True);ax.set_yticks(np.arange(.5,len(methods)-1),minor=True)
    ax.grid(which='minor',color='white',lw=1.8)
    ax.tick_params(which='minor',length=0)
    ax.axvline(2.5,color='white',lw=5)
    for a in ax.spines.values():a.set_visible(False)
    for cx,t in [(.25,'A51 动作'),(.75,'B51 动作')]:ax.text(cx,1.036,t,transform=ax.transAxes,ha='center',color='#516780',fontsize=10)
f.text(.045,.092,'每题用 4 条提案计算分数，用另 4 条在真实与替换首图条件下提出的动作估计收益，再交换两半。0.500 为随机基准。',color='#435c72')
f.text(.045,.039,'I51 为 Immediate，D51 为 Delay。各列共享原始题目和独立重答结果，不能视为六批独立实验。',color='#435c72')
for ext in ['png','pdf']:f.savefig('server_auroc.'+ext,dpi=160)
