import asyncio
import json
import random
import re
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

from playwright.async_api import (
    async_playwright,
    TimeoutError as PlaywrightTimeoutError,
)


async def resolve_google_redirects(page, application_links: list[str]) -> list[str]:
    """
    Resolve Google Jobs /goto links to external application destinations.

    Unresolvable Google redirect URLs are omitted rather than being presented
    downstream as direct employer URLs. Already-external URLs are preserved.
    """
    resolved_links: list[str] = []
    seen: set[str] = set()

    for original_url in application_links:
        final_url = original_url
        parsed = urlsplit(original_url)
        is_google_goto = (
            (parsed.hostname or "").lower()
            in {"google.com", "www.google.com", "google.co.in", "www.google.co.in"}
            and parsed.path.rstrip("/") == "/goto"
        )

        try:
            if is_google_goto:
                response = await page.context.request.get(
                    original_url,
                    timeout=15000,
                    max_redirects=10,
                )
                final_url = response.url
                await response.dispose()

            normalized = normalize_application_url(final_url, page.url)
            if normalized and normalized not in seen:
                seen.add(normalized)
                resolved_links.append(normalized)
            elif is_google_goto:
                print(f"Google redirect did not resolve to an external URL: {original_url}")

        except Exception as exc:
            print(f"Could not resolve application link {original_url}: {exc}")
            # Keep an external URL if resolution failed; never keep a Google
            # /goto URL as though it were a direct application destination.
            if not is_google_goto:
                normalized = normalize_application_url(original_url, page.url)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    resolved_links.append(normalized)

    return resolved_links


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
    """Build a Google Jobs search URL from the supplied search filters."""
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

    from urllib.parse import urlencode

    return f"https://www.google.com/search?{urlencode(params)}"


def normalize_application_url(raw_url: object, base_url: str) -> Optional[str]:
    """
    Normalize an application URL and reject non-web or Google navigation URLs.

    This function intentionally does not resolve redirect chains. It extracts
    the href exposed by the page and keeps the original destination when it is
    a normal HTTP(S) URL.
    """
    if not isinstance(raw_url, str):
        return None

    raw_url = raw_url.strip()
    if not raw_url:
        return None

    try:
        absolute_url = urljoin(base_url, raw_url)
        parsed = urlsplit(absolute_url)

        if parsed.scheme.lower() not in {"http", "https"}:
            return None
        if not parsed.hostname:
            return None
        if parsed.username or parsed.password:
            return None

        hostname = parsed.hostname.lower()

        # Google Jobs wraps provider links in /goto?url=... redirects.
        # Retain this specific form temporarily for resolve_google_redirects().
        if (
            hostname in {"google.com", "www.google.com", "google.co.in", "www.google.co.in"}
            and parsed.path.rstrip("/") == "/goto"
        ):
            return urlunsplit(
                (parsed.scheme.lower(), parsed.netloc, parsed.path, parsed.query, "")
            )

        # Reject other Google navigation/search URLs.
        if hostname == "google.com" or hostname.endswith(".google.com"):
            return None
        if hostname == "google.co.in" or hostname.endswith(".google.co.in"):
            return None

        # Remove fragments, which are not needed for an application URL.
        return urlunsplit(
            (
                parsed.scheme.lower(),
                parsed.netloc,
                parsed.path,
                parsed.query,
                "",
            )
        )
    except (TypeError, ValueError):
        return None


async def extract_application_links(detail_pane, page) -> list[str]:
    """
    Extract application-link candidates from the selected Google Jobs panel.

    The actual provider elements are anchors (<a href="...">). Google may
    wrap their destinations in /goto URLs, which are resolved separately.
    """
    collected: list[str] = []
    seen: set[str] = set()

    async def add_anchor_results(locator) -> None:
        try:
            anchors = await locator.evaluate_all(
                """
                elements => elements.map(a => {
                    const text = (a.innerText || a.textContent || "").trim();
                    const aria = (a.getAttribute("aria-label") || "").trim();
                    const title = (a.getAttribute("title") || "").trim();
                    const parentText = (a.parentElement?.innerText || "").trim().slice(0, 500);
                    return {
                        href: a.href || a.getAttribute("href") || "",
                        text,
                        aria,
                        title,
                        context: parentText
                    };
                })
                """
            )
        except Exception as exc:
            print(f"Unable to inspect application anchors: {exc}")
            return

        for item in anchors:
            label = " ".join(
                str(item.get(key) or "")
                for key in ("text", "aria", "title", "context")
            )
            if not re.search(
                r"apply|application|company site|employer site",
                label,
                flags=re.IGNORECASE,
            ):
                continue

            url = normalize_application_url(item.get("href"), page.url)
            if url and url not in seen:
                seen.add(url)
                collected.append(url)

    # Scope the first pass to the selected job detail pane.
    await add_anchor_results(detail_pane.locator("a[href]"))

    # Some Google layouts render provider anchors outside the detail pane.
    await add_anchor_results(page.locator("a[href]"))

    return collected


async def debug_application_elements(detail_pane, page, job_number):
    """
    Diagnostic only.
    Inspect anchors, buttons and clickable elements
    without clicking or submitting anything.
    """

    selectors = [
        "a[href]",
        "[role='link']",
        "[role='button']",
        "button",
    ]

    results = []

    for selector in selectors:
        try:
            elements = await detail_pane.locator(selector).evaluate_all(
                """
                elements => elements.map(element => ({
                    tag: element.tagName,
                    text: (element.innerText || element.textContent || "")
                        .trim().slice(0, 250),
                    href: element.href || element.getAttribute("href"),
                    aria_label: element.getAttribute("aria-label"),
                    title: element.getAttribute("title"),
                    role: element.getAttribute("role"),
                    class_name: element.className?.toString().slice(0, 200),
                    outer_html: element.outerHTML.slice(0, 1000)
                }))
                """
            )

            results.append({
                "scope": "detail_pane",
                "selector": selector,
                "elements": elements
            })

        except Exception as exc:
            results.append({
                "scope": "detail_pane",
                "selector": selector,
                "error": str(exc)
            })

    # Inspect the page as well, because application elements
    # might be rendered outside the detail panel.
    for selector in selectors:
        try:
            elements = await page.locator(selector).evaluate_all(
                """
                elements => elements.map(element => ({
                    tag: element.tagName,
                    text: (element.innerText || element.textContent || "")
                        .trim().slice(0, 250),
                    href: element.href || element.getAttribute("href"),
                    aria_label: element.getAttribute("aria-label"),
                    title: element.getAttribute("title"),
                    role: element.getAttribute("role"),
                    class_name: element.className?.toString().slice(0, 200),
                    outer_html: element.outerHTML.slice(0, 1000)
                }))
                """
            )

            results.append({
                "scope": "full_page",
                "selector": selector,
                "elements": elements
            })

        except Exception as exc:
            results.append({
                "scope": "full_page",
                "selector": selector,
                "error": str(exc)
            })

    from pathlib import Path
    import json

    output_dir = Path("data/debug")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"job_{job_number}_dom.json"

    output_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"[DEBUG] DOM inspection saved: {output_file}")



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
    """
    Search Google Jobs and return job records with external application URLs.

    `apply_links` remains a list[str] for compatibility with the existing
    LangChain tool and LangGraph enrichment node.
    """
    results: list[dict] = []
    seen_urls: set[str] = set()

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

    # IMPORTANT: launch_persistent_context returns a BrowserContext.
    # It must be closed before async_playwright exits.
    async with async_playwright() as playwright:
        context = None

        try:
            context = await playwright.chromium.launch_persistent_context(
                user_data_dir="./google_profile",
                headless=headless,
                args=["--disable-blink-features=AutomationControlled"],
            )

            page = await context.new_page()

            response = await page.goto(
                search_url,
                wait_until="domcontentloaded",
                timeout=60000,
            )

            print("Final URL:", page.url)

            if response:
                print("HTTP Status:", response.status)

            if "/sorry/" in page.url:
                print("Google CAPTCHA detected. Stopping search.")
                return results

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

            while len(results) < target_jobs:
                count = await job_rows.count()

                if count == 0:
                    print("No more job cards available.")
                    break

                new_found = False

                for index in range(count):
                    if len(results) >= target_jobs:
                        break

                    row = job_rows.nth(index)

                    try:
                        share_url = await row.get_attribute("data-share-url")

                        if not share_url or share_url in seen_urls:
                            continue

                        seen_urls.add(share_url)
                        new_found = True

                        await row.scroll_into_view_if_needed()
                        await row.click()

                        await asyncio.sleep(random.uniform(1.0, 1.8))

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
                                f"Skipping job {index + 1}: "
                                "Details did not load."
                            )
                            continue

                        title = (
                            await detail_pane.get_attribute("data-title")
                        ) or ""

                        expand_btn = detail_pane.locator(
                            "xpath=.//div"
                            "[@role='button' or @class]"
                            "[.//span[normalize-space()="
                            "'Show full description']]"
                        ).first

                        try:
                            if await expand_btn.is_visible(timeout=1500):
                                await expand_btn.click()
                                await asyncio.sleep(
                                    random.uniform(0.4, 0.8)
                                )
                        except PlaywrightTimeoutError:
                            pass

                        description = await detail_pane.inner_text()

                        await debug_application_elements(
                            detail_pane,
                            page,
                            len(results) + 1,
                        )

                        # Extract application links
                        apply_links = await extract_application_links(
                            detail_pane,
                            page,
                        )

                        # Resolve Google /goto redirects. The extractor and
                        # resolver both use list[str] to preserve the job schema.
                        apply_links = await resolve_google_redirects(
                            page,
                            apply_links,
                        )

                        print(f"Application links found: {len(apply_links)}")
                        for link in apply_links:
                            print(f"Application URL: {link}")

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
                        print(
                            f"    Application links found: "
                            f"{len(apply_links)}"
                        )

                    except Exception as job_error:
                        print(
                            f"Skipping job {index + 1} due to error: "
                            f"{job_error}"
                        )
                        continue

                if len(results) >= target_jobs:
                    break

                if not new_found:
                    print("No additional jobs found.")
                    break

                try:
                    await job_rows.last.scroll_into_view_if_needed()
                    await asyncio.sleep(random.uniform(1.5, 2.5))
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

        finally:
            # Close the persistent context while Playwright is still active.
            if context is not None:
                try:
                    await context.close()
                except Exception as close_error:
                    print(f"Browser cleanup error: {close_error}")

    # Save whatever was successfully scraped, including partial results.
    try:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(f"\nSaved {len(results)} jobs to {output_path}")

    except Exception as save_error:
        print(f"Unable to save results: {save_error}")

    if results:
        total_with_links = sum(
            1 for job in results if job.get("apply_links")
        )
        print(
            f"\nSuccessfully retrieved {len(results)} job listing(s)."
        )
        print(
            f"Listings with application links: "
            f"{total_with_links}/{len(results)}"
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



