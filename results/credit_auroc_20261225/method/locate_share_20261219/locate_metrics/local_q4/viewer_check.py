from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--disable-gpu','--disable-background-networking'])
    page=b.new_page()
    page.route('**/*',lambda r:r.continue_() if r.request.url.startswith('file:') else r.abort())
    err=[];page.on('pageerror',lambda e:err.append(str(e)))
    page.goto((Path('viewer.html').resolve()).as_uri())
    assert page.locator('#which option').count()==303
    for choice in ['plus','minus','same','all']:
        page.select_option('#group',choice)
        print(choice,page.locator('#which option').count())
        page.click('#next')
        page.wait_for_function('document.images.length===6 && Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)')
    assert not err,err
    print('Viewer OK')
    b.close()
