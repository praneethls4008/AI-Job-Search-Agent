
import asyncio
import json
import random

from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlencode

from playwright.async_api import (
    async_playwright,
    TimeoutError as PlaywrightTimeoutError,
)


def build_google_jobs_url(
    job_title: str = "SDET",
    location: str = "Hyderabad",
    skills: Optional[str] = None,
    date_posted: Optional[
        Literal["today", "3days", "week", "month"]
    ] = None,
    employment_type: Optional[
        Literal["FULLTIME", "PARTTIME", "CONTRACTOR", "INTERN"]
    ] = None,
    remote_only: bool = False,
    gl: str = "in",
    hl: str = "en",
    extra_chips: Optional[list[str]] = None,
) -> str:

    query_parts = [job_title, skills, location]

    if remote_only:
        query_parts.append("remote")

    query = " ".join(
        part.strip()
        for part in query_parts
        if part and part.strip()
    )

    params = {
        "q": query,
        "udm": "8",
        "gl": gl,
        "hl": hl,
    }

    chips = []

    if date_posted:
        chips.append(f"date_posted:{date_posted}")

    if employment_type:
        chips.append(f"employment_type:{employment_type}")

    if remote_only:
        chips.append("gws_wiz_job_wfh:1")

    if extra_chips:
        chips.extend(extra_chips)

    if chips:
        params["chips"] = ",".join(chips)

    return (
        f"https://www.google.com/search?"
        f"{urlencode(params)}"
    )


async def search_google_jobs(
    job_title: str = "SDET",
    location: str = "Hyderabad",
    skills: Optional[str] = None,
    date_posted: Optional[
        Literal["today", "3days", "week", "month"]
    ] = None,
    employment_type: Optional[
        Literal["FULLTIME", "PARTTIME", "CONTRACTOR", "INTERN"]
    ] = None,
    remote_only: bool = False,
    gl: str = "in",
    hl: str = "en",
    extra_chips: Optional[list[str]] = None,
    target_jobs: int = 15,
    headless: bool = False,
    output_file: str = "sdet_jobs.json",
) -> list[dict]:

    results = []
    seen_urls = set()
    browser = None

    if target_jobs < 1:
        print("Invalid target_jobs. Returning empty results.")
        return results

    search_url = build_google_jobs_url(
        job_title=job_title,
        location=location,
        skills=skills,
        date_posted=date_posted,
        employment_type=employment_type,
        remote_only=remote_only,
        gl=gl,
        hl=hl,
        extra_chips=extra_chips,
    )

    print(f"\nNavigating to: {search_url}")

    try:

        async with async_playwright() as p:

            browser = await p.chromium.launch_persistent_context(
                user_data_dir="./google_profile",
                headless=headless,
                args=[
                    "--disable-blink-features=AutomationControlled"
                ],
            )

            page = await browser.new_page()

            try:

                response = await page.goto(
                    search_url,
                    wait_until="domcontentloaded",
                    timeout=60000,
                )

                print("Final URL:", page.url)

                if response:
                    print("HTTP Status:", response.status)

                # CAPTCHA / unusual traffic
                if "/sorry/" in page.url:
                    print("Google CAPTCHA detected. Stopping search.")
                    return results

                # Detect Google Jobs cards
                job_rows = page.locator(
                    "xpath=//infinity-scrolling//div"
                    "[@data-share-url and @jscontroller]"
                )

                try:

                    await job_rows.first.wait_for(
                        state="visible",
                        timeout=15000,
                    )

                except PlaywrightTimeoutError:

                    print(
                        "Google Jobs listings were not detected. "
                        "Returning empty results."
                    )

                    return results

                print("Google Jobs page detected.")

                # Scrape available jobs
                while len(results) < target_jobs:

                    count = await job_rows.count()

                    if count == 0:
                        print("No more job cards available.")
                        break

                    new_found = False

                    for i in range(count):

                        if len(results) >= target_jobs:
                            break

                        row = job_rows.nth(i)

                        try:

                            share_url = await row.get_attribute(
                                "data-share-url"
                            )

                            if not share_url or share_url in seen_urls:
                                continue

                            seen_urls.add(share_url)
                            new_found = True

                            await row.scroll_into_view_if_needed()
                            await row.click()

                            await asyncio.sleep(
                                random.uniform(1.2, 2.0)
                            )

                            # Find the active detail panel
                            detail_pane = page.locator(
                                "xpath=//div[@data-title "
                                "and @data-is-preview='false']"
                            ).first

                            try:

                                await detail_pane.wait_for(
                                    state="visible",
                                    timeout=8000,
                                )

                            except PlaywrightTimeoutError:

                                print(
                                    f"Skipping job {i + 1}: "
                                    "Details did not load."
                                )

                                continue

                            title = (
                                await detail_pane.get_attribute(
                                    "data-title"
                                )
                            ) or ""

                            # Expand full description if available
                            expand_btn = detail_pane.locator(
                                "xpath=.//div"
                                "[@role='button' or @class]"
                                "[.//span[normalize-space()="
                                "'Show full description']]"
                            ).first

                            try:

                                if await expand_btn.is_visible(
                                    timeout=1500
                                ):

                                    await expand_btn.click()

                                    await asyncio.sleep(
                                        random.uniform(0.5, 1.0)
                                    )

                            except PlaywrightTimeoutError:
                                pass

                            # Extract description
                            description = (
                                await detail_pane.inner_text()
                            )

                            # Extract external application links
                            apply_links = (
                                await detail_pane.locator(
                                    "a[href^='http']"
                                ).evaluate_all(
                                    """
                                    els => [...new Set(
                                        els.map(e => e.href).filter(
                                            h => !h.includes('google.com')
                                        )
                                    )]
                                    """
                                )
                            )

                            job = {
                                "title": title,
                                "google_share_url": share_url,
                                "apply_links": apply_links,
                                "description": description,
                            }

                            results.append(job)

                            print(
                                f"[{len(results)}/{target_jobs}] "
                                f"Scraped: {title or 'Untitled job'}"
                            )

                        except Exception as job_error:

                            print(
                                f"Skipping job {i + 1} due to error: "
                                f"{job_error}"
                            )

                            continue

                    # Stop if no new jobs were discovered
                    if not new_found:
                        print("No additional jobs found.")
                        break

                    if len(results) >= target_jobs:
                        break

                    # Trigger Google infinite scrolling
                    try:

                        await job_rows.last.scroll_into_view_if_needed()

                        await asyncio.sleep(
                            random.uniform(2.0, 3.0)
                        )

                    except Exception as scroll_error:

                        print(
                            "Unable to load additional jobs: "
                            f"{scroll_error}"
                        )

                        break

            except PlaywrightTimeoutError as error:

                print(f"Page navigation timed out: {error}")

            except Exception as error:

                print(f"Scraping error: {error}")

    except Exception as error:

        print(f"Browser initialization error: {error}")

    finally:

        # Always save whatever was successfully scraped
        try:

            output_path = Path(output_file)

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with output_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    results,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            print(f"\nSaved {len(results)} jobs to {output_path}")

        except Exception as save_error:

            print(f"Unable to save results: {save_error}")

        # Always close browser
        if browser:

            try:
                await browser.close()

            except Exception as close_error:
                print(f"Browser cleanup error: {close_error}")

    # Final status
    if results:

        print(
            f"\nSuccessfully retrieved {len(results)} "
            f"job listing(s)."
        )

    else:

        print(
            "\nNo job listings could be retrieved. "
            "Returning an empty list."
        )

    return results


if __name__ == "__main__":

    asyncio.run(
        search_google_jobs(
            job_title="SDET",
            skills="Playwright",
            location="Hyderabad",
            date_posted="month",
            employment_type="FULLTIME",
            remote_only=False,
            target_jobs=15,
        )
    )
