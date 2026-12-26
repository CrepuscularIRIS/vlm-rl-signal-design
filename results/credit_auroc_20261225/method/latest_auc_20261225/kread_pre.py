from pathlib import Path
s=Path('../../ideaspark_run/condition-continue-credit/commit_retest_20261215/score.py').read_text()
s=s[:s.index("    for f,sha")]+'''    import history
    panel={c['uid']:c for c in read(b/'panel.json')}
    lines=lambda f: {(r['uid'],r['rep']):r for r in map(json.loads,open(f)) if r['arm']=='K'}
    old=lines(b/'results/B.jsonl')
    new=lines('results/B.jsonl')
    assert len(new)==len(old)==1216 and new.keys()==old.keys()
'''+s[s.index('    proc='):]
s=s.replace('from heads import','from bridge.heads import').replace("    @torch.inference_mode()", """        from bridge.patch import patch_to_linear
        patch_to_linear(model)
    @torch.inference_mode()""")
s=s[:s.index("    for stage in")]+'''    for idx,u in enumerate(sorted(panel)):
        if check and idx not in (0,32,64,96,128):continue
        if not check and idx%4!=rank:continue
        file=Path(f'kread/{idx:03}.json')
        if not check and file.exists():continue
        c=panel[u];assert K.sha(c['source'])==c['sha']
        base=replay(c,[],proc)
        assert signature(base,proc)['prefix_sha']==new[u,0]['prefix']
        data=[];cache={}
        for stage,archive in [('fresh',new),('fixed',old)]:
            for i in range(8):
                r=archive[u,i]
                n=r['new_crops']+1
                assert n==len(r['turns']) and r['prefix']==new[u,0]['prefix']
                if n<2:continue
                st=K.clone(base)
                for k in range(2,n+1):
'''+s[s.index("                        turn=r"):s.index("                        heads={a:")]+'''                        h,keep=history.project(st,'latest')
                        assert list(keep)==[0,k]
                        rec=dict(uid=u,i=i,k=k,stage=stage,y=r['Y'],bbox=turn['box_abs'],fam=c['sha'],bench=c['benchmark'],mc=int(bool(c['case']['choices'])),prefix=r['prefix'])
                        for name,state in [('raw',h),('neutral',neutral(h,k))]:
                            text,_,_,_=K.R.render_fast(state,proc)
                            key=(text,tuple(rec['bbox']))
                            if key not in cache:cache[key]=score(state,k,{'G0':templates(k)['G0']})
                            rec[name]=cache[key].get('G0',{})
                        data.append(rec)
        if not check:
            file.with_suffix('.tmp').write_text(json.dumps(data,allow_nan=False))
            file.with_suffix('.tmp').replace(file)
        print(rank,idx,len(data),count,round(time.time()-tick,1),flush=True)
if __name__=='__main__':worker(int(sys.argv[1]),sys.argv[1]=='-1')
'''
Path('kread.py').write_text(s)
