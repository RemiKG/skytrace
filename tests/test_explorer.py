"""Browser checks for the public explorer. Run with pytest and Playwright Chromium."""

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import os
import tempfile
import unittest

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@contextmanager
def server():
    http = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHandler, directory=str(DOCS))
    )
    thread = Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:" + str(http.server_port)
    finally:
        http.shutdown()
        thread.join()
        http.server_close()


def fixture():
    # Synthetic interface test values are never included in the dashboard feed.
    utc = "2025-04-01T"
    airports = [
        {"id": "KORD", "name": "Chicago O’Hare", "lat": 41.97, "lon": -87.9},
        {"id": "KBTV", "name": "Burlington", "lat": 44.47, "lon": -73.15},
    ]
    rows = []
    for s in airports:
        for hour in (0, 6):
            r = {
                "station": s["id"],
                "mode": "replay",
                "issue": utc + f"{hour:02d}:00:00Z",
                "valid": utc + f"{hour + 6:02d}:00:00Z",
                "model_c": 8,
                "corrected_c": 10,
                "noaa_c": 9,
                "observed_c": 8,
                "bust_probability": 0.2,
                "bust_threshold_c": 2,
            }
            if hour == 0:
                r["afd"] = {
                    "office": "LOT",
                    "issued_at": "2025-03-31T22:00:00Z",
                    "url": "https://api.weather.gov/products/example",
                    "excerpt": "A cold front reaches the area overnight.",
                }
            rows.append(r)
    rows.append(
        {**rows[-1], "mode": "live", "observed_c": None, "locked_at": utc + "05:50:00Z"}
    )
    return {"airports": airports, "cases": rows, "updated_at": utc + "08:00:00Z"}


@unittest.skipUnless(sync_playwright, "Optional Playwright browser integration")
class Dashboard(unittest.TestCase):
    def test_desktop_and_mobile(self):
        with server() as base, sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            for width, height in [(1440, 960), (390, 844), (320, 700)]:
                page = browser.new_page(viewport={"width": width, "height": height})
                errors = []
                page.on("pageerror", lambda err: errors.append(str(err)))
                page.route(
                    "**/data/feed.json", lambda route: route.fulfill(json=fixture())
                )
                page.goto(base)
                page.wait_for_selector("text=Locked forecast", timeout=8000)
                self.assertTrue(page.locator("#reveal").is_disabled())
                page.locator("#mode-replay").click()
                page.locator("#airport").select_option("KORD")
                self.assertEqual(
                    page.locator(".pin.on").get_attribute("aria-label"),
                    "Select Chicago O’Hare (KORD)",
                )
                self.assertEqual(page.locator("#cycle").input_value(), "1")
                page.locator("#front").click()
                self.assertIn("cold front", page.locator("#afd").inner_text())
                self.assertTrue(page.locator("#outcome").is_hidden())
                page.locator("#reveal").click()
                self.assertIn("NOAA 1.0°C", page.locator("#outcome").inner_text())
                page.locator("#fahrenheit").click()
                self.assertIn("NOAA 1.8°F", page.locator("#outcome").inner_text())
                page.locator("#next").click()
                self.assertTrue(page.locator("#outcome").is_hidden())
                self.assertIn("unit=F", page.url)
                page.reload()
                self.assertEqual(page.locator("#airport").input_value(), "KORD")
                self.assertEqual(
                    page.locator("#fahrenheit").get_attribute("aria-pressed"), "true"
                )
                self.assertTrue(
                    page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                )
                self.assertFalse(errors, errors)
                if os.environ.get("SKYTRACE_UI_SCREENSHOTS"):
                    page.screenshot(
                        path=str(
                            Path(tempfile.gettempdir())
                            / f"skytrace-ui-test-{width}.png"
                        ),
                        full_page=True,
                    )
                page.close()
            browser.close()

    def test_reject_late_lock_and_unavailable_feed(self):
        with server() as base, sync_playwright() as pw:
            b = pw.chromium.launch(headless=True)
            page = b.new_page()
            data = fixture()
            data["cases"][-1]["locked_at"] = data["cases"][-1]["valid"]
            page.route("**/data/feed.json", lambda route: route.fulfill(json=data))
            page.goto(base + "?mode=live")
            page.wait_for_selector("text=No forecast records")
            page.unroute("**/data/feed.json")
            page.route(
                "**/data/feed.json",
                lambda route: route.fulfill(status=503, body="unavailable"),
            )
            page.reload()
            page.wait_for_selector(
                "text=The forecast feed could not be loaded.", strict=False
            )
            b.close()


if __name__ == "__main__":
    unittest.main()
