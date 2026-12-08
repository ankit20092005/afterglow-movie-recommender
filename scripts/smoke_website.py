"""Browser smoke test. Start FastAPI/Streamlit first; install requirements-browser.txt."""

from pathlib import Path
import argparse
import sys

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def ready_images(page) -> None:
    """Wait for poster assets before taking a screenshot, including off-screen cards."""
    page.locator(".poster img").evaluate_all("images => images.forEach(image => image.loading = 'eager')")
    page.wait_for_function("Array.from(document.querySelectorAll('.poster img')).every(image => image.complete && image.naturalWidth > 0)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-url", default="http://127.0.0.1:8501")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    output = ROOT / "reports" / "website"
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100})
        page.goto(args.app_url)
        page.get_by_role("button", name="Add to favorites", exact=True).first.wait_for(timeout=60000)
        ready_images(page)
        page.screenshot(path=str(output / "onboarding.png"))
        for count, title in enumerate(["Toy Story", "Inception", "Interstellar"], start=1):
            field = page.get_by_role("textbox", name="Search for a movie", exact=True)
            field.fill(title)
            field.press("Enter")
            page.get_by_text(title, exact=True).first.wait_for(timeout=30000)
            page.get_by_role("button", name="Add to favorites", exact=True).first.click()
            expect(page.get_by_text(f"{count} of 5 favorites selected", exact=True)).to_be_visible()
        page.get_by_role("button", name="Find my next movie", exact=True).click()
        page.get_by_role("heading", name="Recommended for you", exact=True).wait_for(timeout=30000)
        page.get_by_test_id("stFeedback").first.wait_for()
        ready_images(page)
        page.get_by_test_id("stMain").evaluate("element => element.scrollTo(0, 0)")
        page.screenshot(path=str(output / "homepage.png"))
        before = page.locator(".movie-name").first.inner_text()
        page.get_by_role("radio", name="5 out of 5 stars", exact=True).first.click()
        page.get_by_text("Rating saved. Fresh picks are on their way.", exact=True).wait_for()
        page.wait_for_function("title => document.querySelector('.movie-name')?.textContent !== title", arg=before)
        assert page.get_by_test_id("stException").count() == 0
        assert page.get_by_role("heading", name="Because you watched", exact=False).count() == 1
        page.get_by_role("heading", name="Because you watched", exact=False).scroll_into_view_if_needed()
        ready_images(page)
        page.screenshot(path=str(output / "homepage_rows.png"))
        search = page.get_by_role("textbox", name="Find a film to rate", exact=True)
        search.fill("zzzz no such movie")
        search.press("Enter")
        expect(page.get_by_text("No picks here just yet. Try a different favorite or explore another genre.", exact=True).first).to_be_visible()
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, device_scale_factor=1)
        mobile.goto(args.app_url)
        mobile.get_by_role("button", name="Add to favorites", exact=True).first.wait_for(timeout=60000)
        ready_images(mobile)
        assert mobile.get_by_test_id("stMain").evaluate("el => el.scrollWidth <= el.clientWidth + 2")
        mobile.screenshot(path=str(output / "mobile.png"))
        assert mobile.get_by_test_id("stException").count() == 0
        browser.close()
    print("Browser checks passed: onboarding, recommendation rows, five-star feedback, empty search and mobile layout.")
    print(f"Screenshots: {output}")


if __name__ == "__main__":
    main()
