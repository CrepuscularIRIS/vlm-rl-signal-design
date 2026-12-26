from playwright.sync_api import sync_playwright
from pathlib import Path
import sys
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--disable-gpu','--disable-dev-shm-usage','--no-first-run'])
 w=b.new_page();errs=[];w.on('pageerror',lambda e:errs.append(str(e)))
 w.goto(Path(sys.argv[1]).absolute().as_uri(),timeout=60000)
 w.wait_for_function('document.querySelectorAll("canvas").length>0 && document.querySelector("canvas").height!=150',timeout=12000)
 print(w.locator('#count').inner_text(),w.locator('h2').first.inner_text(),w.locator('article').count(),w.locator('canvas').count(),w.locator('img').first.evaluate('im=>im.naturalWidth'))
 w.locator('canvas').first.click();assert w.locator("dialog").is_visible();w.keyboard.press("Escape")
 w.locator('#type').select_option(index=1);print('dual',w.locator('#count').inner_text())
 w.locator('#type').select_option(index=0);w.locator('#search').fill('o3bench:291');print('search',w.locator('#count').inner_text())
 assert w.locator('article').count()==3 and not errs,errs
 if Path('probe/paired.csv').exists():
  w.locator('#search').fill('');w.locator('#type').select_option(index=13)
  print('reread',w.locator('#count').inner_text())
  assert w.locator('article details').count()==9 and w.locator('#count').inner_text().endswith('/ 32') and not errs
 b.close()
