"""Run from icml root. Write cache outside repository, store the paths and hit counts."""
from pathlib import Path
import sys,hashlib,subprocess,re,concurrent.futures,csv
dest=Path(sys.argv[1])
dest.mkdir(exist_ok=True)
files={}
for path in sorted(list(Path().glob('*.pdf'))+[p for r in ['pdf','papers','method','archive/ideas_20260910_0926/ideaspark_run/vlm-trajectory-construction-survey/phase0_deepread/pdfs'] for p in Path(r).rglob('*.pdf')],key=lambda p:(p.parts[0]=='archive',str(p))):
    key=hashlib.sha256(path.read_bytes()).hexdigest()
    files.setdefault(key,[]).append(path)
patterns=[
r'(?:remov|mask|strip|discard|eras|eliminat|omitt|replac|exclud|suppress|neutraliz|ablat|delet|without|ignor|hid[ed]|isolat|filter|truncat)\w*.{0,85}?(?:caption|thought|reasoning (?:text|trace|token|step|content|chain|path|segment)|rationale|generated text|textual (?:history|context|reasoning|information)|intermediate (?:text|reasoning)|action text|tool requests?)',
r'(?:visual.only|image.only|vision.only|images alone|only the (?:visual|image)|observation.only|no.thought|no.reasoning|neutral (?:text|prompt|caption)|without (?:the )?(?:previous|prior|intermediate) (?:thought|text|reasoning)|text.free|textual (?:bias|interference|leakage)|self.conditioning|reasoning.free|text ablation|text.mask|language ablation)',
r'(?:ground.truth|gold|correct|reference|target) (?:answer|option|response|token|label).{0,90}(?:probabilit|likelihood|logit|log.prob|confidence|score)|(?:probabilit|likelihood|log.prob|logit|confidence).{0,85}?(?:ground.truth|gold|correct|reference|target) (?:answer|option|response|token|label)|teacher.forc',
r'crop|zoom.in|tool (?:call|use|invocation)|visual observation|visual agent|visual tool|visual reasoning']
def work(item):
 i,key=item;path=files[key][0]
 p=dest/f'{key}.txt'
 if not p.exists():
    res=subprocess.run(['pdftotext',str(path),'-'],capture_output=True,check=True)
    p.write_bytes(res.stdout)
 s=p.read_text(errors='replace')
 txt=re.sub(r'\s+',' ',s.replace('-\n',''))
 return [i,key,len(txt),s.count('\f'),*(len(re.findall(pattern,txt,re.I)) for pattern in patterns),str(path),'|'.join(map(str,files[key][1:]))]
with concurrent.futures.ThreadPoolExecutor(5) as pool, (Path(__file__).parent/'screen.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['id','sha','chars','pages','remove','neutral','gold','vision','path','other']);w.writerows(pool.map(work,enumerate(files)))
print(len(files),sum(map(len,files.values())))
