from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--disable-gpu','--disable-dev-shm-usage','--no-first-run'])
 w=b.new_page();errs=[];w.on('pageerror',lambda e:errs.append(str(e)))
 w.goto(Path('viewer.html').absolute().as_uri(),timeout=60000)
 for count in (8,3):
  w.wait_for_function('document.querySelector("canvas")?.height!=150 && document.querySelectorAll("canvas").length>0',timeout=12000)
  print(w.locator('option').count(),w.locator('h2').first.inner_text(),w.locator('article').count())
  assert w.locator('article').count()==count
  w.locator('article nav button').first.click()
  w.locator('canvas').first.click();assert w.locator("dialog").is_visible();w.keyboard.press("Escape")
  w.locator('#ex2').click()
 w.locator('#search').fill('hrbench_8k:631');assert w.locator('option').count()>=1 and not errs,errs
 b.close()
