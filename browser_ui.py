"""UI integration checks with a simulated status endpoint. No hardware."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, expect

assets = Path(__file__).parent / "static"


def check(browser, width, height):
    page = browser.new_page(viewport=dict(width=width, height=height), has_touch=width < 500)
    state = dict(mode="idle", events=[], profile_exists=True)
    unexpected = []

    def respond(route):
        path = route.request.url.split("qa.local")[-1]
        if path == "/api/status":
            return route.fulfill(json=state)
        if path in ("/", "/static/style.css", "/static/app.js"):
            return route.fulfill(path=assets / (path.split("/")[-1] or "index.html"))
        unexpected.append(path)
        route.abort()

    page.route("**/*", respond)
    page.goto("http://qa.local/")
    expect(page.locator("#badge")).to_have_text("camera off")
    page.locator("#btn-to-setup").click()
    expect(page.locator("#old-pass")).to_be_visible()
    page.locator("#btn-to-login").click()
    expect(page.locator("#login-pass")).to_be_visible()
    state.update(pass_block=8, events=[dict(t="09:00", kind="lock", msg="Paused")])
    expect(page.locator("#badge")).to_have_text("blocked 8s")
    expect(page.locator("#events li")).to_contain_text("Paused")
    state.update(pass_block=0, profile_exists=False)
    expect(page.locator("#new-pass")).to_be_visible()
    expect(page.locator("#old-pass")).to_be_hidden()
    assert not page.locator("#video").get_attribute("src")
    assert not unexpected, unexpected
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
        check(browser, 1440, 900)
        check(browser, 390, 844)
        browser.close()
