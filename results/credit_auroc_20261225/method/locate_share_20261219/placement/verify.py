from pathlib import Path
from playwright.sync_api import sync_playwright
import json,csv
root=Path(__file__).resolve().parent
assert sum(1 for x in csv.DictReader((root/'added.csv').open()))==1835
assert sum(1 for x in csv.DictReader((root/'b11.csv').open()))==8296
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True)
    page=browser.new_page()
    errors=[]
    page.on('pageerror',lambda exc:errors.append(str(exc)))
    page.goto((root/'viewer.html').as_uri())
    def check(n):
        assert page.locator('#count').inner_text()=='1 / '+str(n),page.locator('#count').inner_text()
    check(1835)
    assert '18041' in page.locator('#content').inner_text()
    page.click('#next');page.click('#prev');check(1835)
    page.check('#updates');check(1705);page.uncheck('#updates')
    page.select_option('#filter','two');check(1862)
    page.select_option('#filter','−+ → −−')
    print('unique paths for loss',page.locator('#count').inner_text())
    page.select_option('#filter','');check(35115)
    page.select_option('#mode','test');check(280)
    assert 'DAN DAVIS' in page.locator('#content').inner_text()
    page.fill('#query','hrbench_8k:285');check(1)
    assert page.locator('#cols article').count()==2
    page.set_viewport_size(dict(width=390,height=840))
    assert page.evaluate('document.documentElement.scrollWidth<=390')
    assert not errors,errors
    browser.close()
print('PASS')
