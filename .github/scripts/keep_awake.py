"""Open the Streamlit app and, if it has gone to sleep, click its wake-up button.

Streamlit Community Cloud puts free apps to sleep after about 12 hours without visitors.
The keep-awake workflow runs this every few hours so visitors find the app awake.
"""
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

APP_URL = "https://student-dropout-prediction-mianiela22.streamlit.app/"
WAKE_BUTTON = "button:has-text('get this app back up')"


def main():
    with sync_playwright() as p:
        # GitHub-hosted Ubuntu runners come with Google Chrome, so no browser download is needed
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(10_000)

        wake = page.locator(WAKE_BUTTON)
        if wake.count() and wake.first.is_visible():
            print("App was asleep: clicking the wake-up button")
            wake.first.click()
            try:
                page.wait_for_selector(WAKE_BUTTON, state="detached", timeout=180_000)
            except PlaywrightTimeout:
                print("The wake-up button is still showing after 3 minutes")
                browser.close()
                return 1
            print("App is waking up")
        else:
            print("App is awake")

        browser.close()
        return 0


if __name__ == "__main__":
    sys.exit(main())
