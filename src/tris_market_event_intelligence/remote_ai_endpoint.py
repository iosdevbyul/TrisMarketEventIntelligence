"""Reject local/private compatible endpoints without changing native inference."""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

from tris_market_event_intelligence.local_ai_adapter import LocalInferenceFailure


def require_remote_https(endpoint: str) -> None:
    """Remote providers remain explicit HTTPS; local inference uses the coordinator.

    This is a URL-level guard, not a DNS or network isolation boundary.
    """
    try:
        parsed = urlsplit(endpoint)
        host = (parsed.hostname or "").lower().rstrip(".")
        if (parsed.scheme != "https" or not host or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment
                or parsed.port == 0 or "%" in host or "\\" in host):
            raise ValueError("Invalid remote endpoint")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            # inet_aton also recognizes legacy numeric IPv4 spellings (127.1,
            # decimal integer, hexadecimal, etc.) used by some resolvers.
            try:
                address = ipaddress.ip_address(socket.inet_aton(host))
            except OSError:
                address = None
        if address is not None:
            if not address.is_global or address.is_multicast:
                raise ValueError("Non-public IP")
        elif ("." not in host or host.endswith((".localhost", ".local", ".internal",
                                                ".lan", ".home.arpa"))):
            raise ValueError("Local hostname")
    except ValueError as exc:
        raise LocalInferenceFailure("LOCAL_AI_COMPATIBLE_ENDPOINT_UNSUPPORTED", uncertain=False) from exc
