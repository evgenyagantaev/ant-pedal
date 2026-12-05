"""Скриншот HTML ступени 1 (?hallshot): проверяет, что JS работает без ошибок. python3 shot_ladder1.py"""
from playwright.sync_api import sync_playwright
import os
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"]); pg = b.new_page(viewport={"width": 1400, "height": 1100})
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.goto("file://" + os.path.abspath("anim/ants_arch4.html") + "?hallshot"); pg.wait_for_selector("#hallres", timeout=60000); pg.wait_for_timeout(300)
    print(pg.inner_text("#hallres"), errs, "cHall по умолчанию (без ?hallshot) см. тест")
    pg.screenshot(path="anim/screenshot_ladder1.png", full_page=True)
    pg.goto("file://" + os.path.abspath("anim/ants_arch4.html")); pg.wait_for_timeout(500)
    print("по умолчанию: cHall.checked =", pg.evaluate("document.getElementById('cHall').checked"), "; cCon =", pg.evaluate("document.getElementById('cCon').checked")); b.close()
