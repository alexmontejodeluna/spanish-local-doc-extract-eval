"""Exercise the static and API-backed interfaces with a real browser."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

folder = Path("review_lab")
errors = []
with sync_playwright() as pw:
    chrome = pw.chromium.launch(channel="chrome", headless=True,
                                args=["--disable-dev-shm-usage"])
    page = chrome.new_page(locale="en-GB", viewport={"width": 1366, "height": 1024})
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto((folder / "index.html").resolve().as_uri())
    assert page.locator("#live").is_hidden()
    assert page.locator("#cases button").count() == 40
    assert page.locator("#rows button").count() == 8
    for width in (1366, 768, 360):
        page.set_viewport_size({"width": width, "height": 1050})
        for language in ("en", "es"):
            if page.locator("html").get_attribute("lang") != language:
                page.click("#lang")
            page.screenshot(path=f"review-{language}-{width}.png", full_page=True)
            for i in range(8):
                page.locator("#rows button").nth(i).click()
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
                assert not page.locator("#read").inner_text().startswith("undefined")
    page.select_option("#policy", "selective")
    page.locator("#cases button").nth(8).click()
    assert "supplier_name" in page.locator("#detail").inner_text()
    page.focus("#s0")
    page.keyboard.press("ArrowRight")
    assert "56,07" in page.locator("#price").inner_text()
    with page.expect_download() as event:
        page.click("#download")
    download = json.loads(event.value.path().read_text())
    assert download["assumptions"]["review"] == 4 and len(download["runs"]) == 8
    page.goto("http://127.0.0.1:8000/")
    page.wait_for_selector("#job option", state="attached")
    page.select_option("#job", "DOC-024")
    page.click("#reject")
    page.wait_for_function("document.querySelector('#trace').innerText.includes('rejected')")
    page.select_option("#job", "DOC-002")
    page.select_option("#fault", "lost_ack")
    page.click("#send")
    page.wait_for_function("document.querySelector('#trace').innerText.includes('no_ack')")
    page.select_option("#fault", "none")
    page.click("#send")
    page.wait_for_function("document.querySelector('#trace').innerText.includes('acknowledged')")
    page.reload()
    page.wait_for_function("document.querySelector('#counts').innerText.startsWith('2 ')")
    print("Both languages, 8 policies, 3 widths, review, recovery, download and persistence OK")
    assert not errors, errors
    chrome.close()
