from pathlib import Path
p=Path('extra_gpu.py')
def tune(s):
 return s.replace("cf_inputs.json","local_inputs.json").replace("limit_mm_per_prompt={'image':6}","limit_mm_per_prompt={'image':2,'video':0}").replace('gpu_memory_utilization=.76','gpu_memory_utilization=.82').replace('gpu_memory_utilization=.79','gpu_memory_utilization=.82').replace('enforce_eager=True','enforce_eager=True').replace("max_num_batched_tokens=32768","max_num_batched_tokens=24576")
s=tune(p.read_text()).replace("[part::4]","[part::1]").replace('i:i+2','i:i+4').replace('len(todo),2','len(todo),4').replace('max_num_seqs=48','max_num_seqs=96')
s=s.replace("if not todo:return","if not todo:return None").replace(' eng=LLM(', ' eng=LLM(')
s=s.replace("if __name__=='__main__':main()", " return eng\nif __name__=='__main__':main()")
s=s.replace("mode=='prop':jobs=propose(a,e);meta=[]","mode=='prop':jobs=propose(a,e);meta=[]")
s=s.replace("            save(root/", """            if mode=='prop':
                _,derived=reader(a,env(a),rows)
                Path('metadata').mkdir(exist_ok=True)
                save(Path('metadata')/(a['id']+'.json'),dict(meta=derived))
            save(root/""")
Path('lgpu.py').write_text(s)
s=tune(Path('extra_cont.py').read_text()).replace("src/'read'/","src/'metadata'/").replace('i%4==rank','i%1==rank').replace('import gpu as g','import lgpu as g').replace("def run():","def run(previous=None):").replace('eng=LLM(','eng=previous or LLM(')
s=s.replace("if __name__=='__main__':run()",'''if __name__=='__main__':
 stage=sys.argv[1]; mode1='prop' if stage=='actor' else 'read'
 sys.argv[1]=mode1
 engine=g.main()
 Path(mode1+'.done').write_text('0')
 sys.argv[1]=stage
 run(engine)
 Path(stage+'.done').write_text('0')
''')
Path('lcont.py').write_text(s)
