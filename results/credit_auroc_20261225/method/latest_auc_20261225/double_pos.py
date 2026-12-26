exec(open('positive.py').read().split('\na=frames()')[0])
for prot in ['full','latest']:
    source=Path('frame.py').read_text()
    if prot=='full':
        source=source.replace("D/'records/rows'","C/'gold_condition_20261212/data/rows'")
    exec(source)
    a=frames()
    v=read('local_'+prot+'_labels.csv').query('y==1 and nxt==nxt').merge(a,on=['uid','rep','y','k'],validate='1:1',suffixes=('','_reconstructed'))
    assert len(v)==320 and (v.sha==v.fam).all()
    assert np.allclose(v.post,v.p) and np.allclose(v.nxt,v.d) and np.allclose(v.pre,v.a)
    v['incl']=1.
    for key in ['late_only','later']:score(v,prot,key)
d=pd.DataFrame(rows);d.to_csv('double_positive.csv',index=False)
print(d.query("target=='late_only'")[['scope','score','auc','lo','hi','diff','dlo','dhi']].round(3).to_string(index=False))
