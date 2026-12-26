from playwright.sync_api import sync_playwright
from pathlib import Path
import shutil
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=shutil.which('google-chrome'))
 page=b.new_page(); errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto(Path('cases.html').resolve().as_uri())
 for w,h in [(1350,860),(390,840)]:
  page.set_viewport_size(dict(width=w,height=h))
  print(w,page.evaluate('document.body.scrollWidth'))
  print(page.evaluate('''()=>{let n=0;for(let j=0;j<data.length;j++){pick.selectedIndex=j;reset();for(const a of Array.from(arm.options).map(o=>o.value)){arm.value=a;for(let i=0;i<=data[j][a].n;i++){render(i);if(document.body.scrollWidth>innerWidth || !el('caption').textContent || (i<data[j][a].n && !el('zoom').firstChild))throw Error(a+j+" step "+i);n++}}}return n}'''))
 print(errors)
 assert not errors
 b.close()
