from pathlib import Path
import pandas as pd
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
 b=p.chromium.launch(headless=True,executable_path='/usr/bin/google-chrome')
 for file,csv in [('AUROC.html','coverage.csv'),('supplement.html','supplement.csv')]:
    pg=b.new_page(viewport=dict(width=1440,height=900))
    errors=[]
    pg.on('pageerror',lambda ex:errors.append(str(ex)))
    pg.goto(Path(file).resolve().as_uri())
    sel=lambda q: pg.locator(q)
    assert len(errors)==0,errors
    n=len(pd.read_csv(csv,low_memory=False))
    assert str(n) in sel('#count').inner_text()
    assert sel('tbody tr').count()==100
    sel('#next').click();assert sel('#count').inner_text().startswith('101')
    sel('#prev').click()
    sel('#q').fill('late_only')
    assert 0<sel('tbody tr').count()<=100 and 'late_only' in sel('tbody tr').first.inner_text()
    print(file,n,sel('#count').inner_text())
    sel('#reset').click();sel('#b').select_option(index=1)
    assert sel('tbody tr').count()>0 and len(errors)==0,errors
    pg.close()
 b.close()
