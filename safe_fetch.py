"""Fetches a web page the user asked for, but never one inside this computer or its network."""
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
MAX_REDIRECTS = 3


def check_public(url):
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter a full web address that starts with http:// or https://.")
    try:
        found = socket.getaddrinfo(parts.hostname, None)
    except (OSError, UnicodeError):
        raise ValueError("That website could not be found.") from None
    if not all(ipaddress.ip_address(entry[4][0]).is_global for entry in found):
        raise ValueError("Only public websites can be scanned.")


def fetch(url):
    # Redirects are followed by hand, so each new address is checked too.
    for _ in range(MAX_REDIRECTS + 1):
        check_public(url)
        response = requests.get(url, headers=HEADERS, timeout=10, allow_redirects=False)
        if not response.is_redirect:
            return response.text
        url = urljoin(url, response.headers["Location"])
    raise ValueError("That link redirects too many times.")
