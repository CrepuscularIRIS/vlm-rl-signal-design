from pathlib import Path
import pandas as pd
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome')
 pg=b.new_page(viewport=dict(width=1440,height=900))
 errors=[]
 pg.on('pageerror',lambda ex:errors.append(str(ex)))
 pg.goto(Path('AUROC.html').resolve().as_uri())
 sel=lambda q:pg.locator(q)
 assert not errors,errors
 n=len(pd.read_csv('index.csv',low_memory=False))
 assert sel('tbody tr').count()>0
 sel('#reset').click()
 assert int(sel('#count').inner_text().split(' ')[0])==n
 assert sel('tbody tr').count()==100
 v=sel('tbody tr').first.inner_text();sel('#next').click()
 assert '2 /' in sel('#count').inner_text()
 sel('#prev').click();assert v==sel('tbody tr').first.inner_text()
 sel('#query').fill('removed abs_next')
 assert 0<sel('tbody tr').count()<=100 and 'abs_next' in sel('tbody tr').first.inner_text()
 sel('#reset').click();sel('#panel').select_option('九榜 · 换图续裁')
 sel('#target').select_option('sign');sel('#bench').select_option('MACRO')
 assert sel('tbody tr').count()>0 and not errors,errors
 print(n,sel('#count').inner_text(),sel('tbody tr').first.inner_text())
 b.close()
