from playwright.async_api import async_playwright

async def search_company_jobs(url: str):
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )

        page = await browser.new_page()

        await page.goto(
            url,
            wait_until='domcontentloaded'
        )

        await page.locator(
            'body'
        ).wait_for()

        content = await page.locator(
            "body"
        ).inner_text()

        await browser.close()

        return content
