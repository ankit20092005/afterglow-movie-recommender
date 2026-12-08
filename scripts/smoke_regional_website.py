"""Verify the running Hindi/Bengali onboarding and rating flow in Chromium."""

from pathlib import Path

from playwright.sync_api import sync_playwright, expect


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "reports/website"
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for cinema, label, titles in [
            ("bollywood", "Bollywood (Hindi)", ["Dangal", "Kahaani", "3 Idiots"]),
            ("bengali", "Bengali", ["Baishe Srabon", "Chotushkone", "Vinci Da"]),
        ]:
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.goto("http://127.0.0.1:8501")
            page.get_by_test_id("stRadioGroup").get_by_text(label, exact=True).click()
            expect(page.get_by_role("radio", name=label, exact=True)).to_be_checked()
            for count, title in enumerate(titles, start=1):
                field = page.get_by_role("textbox", name="Search for a movie", exact=True)
                field.fill(title)
                field.press("Enter")
                page.get_by_text(title, exact=True).first.wait_for()
                # A title may already be on the previous browse row; wait for
                # the search rerun to replace that row before clicking its button.
                expect(page.locator(".movie-name")).to_have_count(1)
                expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
                page.get_by_role("button", name="Add to favorites", exact=True).first.click()
                expect(page.get_by_text(f"{count} of 5 favorites selected", exact=True)).to_be_visible()
                expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning")
            page.get_by_role("button", name="Find my next movie", exact=True).click()
            page.get_by_role("heading", name="Recommended for you", exact=True).wait_for()
            page.get_by_test_id("stFeedback").first.wait_for()
            assert page.get_by_test_id("stException").count() == 0
            page.locator(".poster img").evaluate_all("images => images.forEach(image => image.loading = 'eager')")
            page.wait_for_function("Array.from(document.querySelectorAll('.poster img')).every(image => image.complete && image.naturalWidth > 0)")
            page.get_by_test_id("stMain").evaluate("element => element.scrollTo(0,0)")
            page.screenshot(path=str(output / f"{cinema}.png"))
            before = page.locator(".movie-name").first.inner_text()
            page.get_by_role("radio", name="5 out of 5 stars", exact=True).first.click()
            page.wait_for_function("title => document.querySelector('.movie-name')?.textContent !== title", arg=before)
            assert page.get_by_test_id("stException").count() == 0
            if cinema == "bengali":
                page.set_viewport_size({"width": 390, "height": 844})
                page.get_by_test_id("stMain").evaluate("element => element.scrollTo(0,0)")
                assert page.get_by_test_id("stMain").evaluate("el => el.scrollWidth <= el.clientWidth + 2")
                page.screenshot(path=str(output / "bengali_mobile.png"))
            page.close()
            print(f"{label}: onboarding, posters and rating refresh passed.", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
