from app.graphs.job_search_graph import (
    is_safe_browser_url,
)


def test_valid_https_url():

    assert is_safe_browser_url(
        "https://careers.example.com/jobs/123"
    )


def test_valid_http_url():

    assert is_safe_browser_url(
        "http://example.com/jobs/123"
    )


def test_reject_localhost():

    assert not is_safe_browser_url(
        "http://localhost:8000"
    )


def test_reject_private_ip():

    assert not is_safe_browser_url(
        "http://192.168.1.10"
    )


def test_reject_file_scheme():

    assert not is_safe_browser_url(
        "file:///etc/passwd"
    )


def test_reject_url_credentials():

    assert not is_safe_browser_url(
        "https://user:password@example.com"
    )


def test_reject_empty_url():

    assert not is_safe_browser_url("")