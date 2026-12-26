from pathlib import Path
r=Path('../gold_location_20261224/gpu.py').read_text().replace('from pathlib import Path','from pathlib import Path\nfrom view import ids_view')
r=r.replace("def req(ids,images):return",'''def req(ids,images):
 ids,images,_=ids_view(ids,images)
 assert len(images)==ids.count(151655)==2
 return''').replace("assert sha(json.dumps(list(o.prompt_token_ids),separators=(',',':')).encode())==a['state']","assert list(o.prompt_token_ids).count(151652)==2")
r=r.replace("items=list(enumerate(json.load(open('inputs.json'))))","items=list(enumerate(json.load(open('../gold_location_20261224/inputs.json'))))")
r=r.replace("range(0,len(todo),2)","range(0,len(todo),4)").replace("todo[i:i+2]","todo[i:i+4]").replace("max_num_seqs=48","max_num_seqs=128")
Path('gpu.py').write_text(r)
r=Path('../gold_echo_20261224/balanced/cont.py').read_text().replace("src=Path('../gold_location_20261224')","src=Path('.')").replace("src/'inputs.json'","src/'../gold_location_20261224/inputs.json'")
r=r.replace("forced=g.ask(ids,ec.images)['prompt_token_ids']","forced=g.ask(ids,ec.images)['prompt_token_ids']").replace("assert len(ec.images)==ids.count(151655)==forced.count(151655)","assert len(ec.images)==ids.count(151655) and forced.count(151655)==2").replace("if ec.remaining==0:assert forced==ids+enc(g.pref(6))","if ec.remaining==0:assert forced==g.req(ids,ec.images)['prompt_token_ids']+enc(g.pref(6))")
r=r.replace("s=sts[0];assert s.ids.count(151655)==len(s.e.images)","s=sts[0]").replace("requests.append(dict(prompt_token_ids=s.ids,multi_modal_data={'image':s.e.images.copy()},multi_modal_uuids={'image':[s.fam+'-'+str(box) for box in s.e.boxes]}))","""inp=g.req(s.ids,s.e.images) if s.arm=='free' else dict(prompt_token_ids=s.ids,multi_modal_data={'image':[s.e.images[0],s.e.images[-1]]})
                assert len(inp['multi_modal_data']['image'])==inp['prompt_token_ids'].count(151655)==2
                requests.append(inp)""")
r=r.replace("mm_processor_cache_gb=24","mm_processor_cache_gb=6")
r=r.replace("assert not err and v['finish']=='stop'","""if m['kind']=='invalid':
        keys.append('done'+str(j));continue
    assert not err and v['finish']=='stop'""")
Path('cont.py').write_text(r)
