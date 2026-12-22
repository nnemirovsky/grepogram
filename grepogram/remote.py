"""What every model that runs somewhere else shares.

For now that is one question, asked by :mod:`grepogram.config` when it validates an endpoint:
is the host on this machine or on a network of the user's own. This module imports nothing of
grepogram's, so the config can import it.
"""

import ipaddress
import re
from urllib.parse import urlsplit

_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "::1/128",
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "100.64.0.0/10",
    )
)
"""Loopback, RFC 1918 and the range Tailscale hands out."""
_SINGLE_LABEL = re.compile(r"[a-z0-9]([a-z0-9_-]*[a-z0-9])?")
_NUMERIC_HOST = re.compile(r"[0-9]+|0x[0-9a-f]*")
"""An IPv4 address written as one number: ``134744072`` is 8.8.8.8 to a resolver."""
_TAILNET_SUFFIX = ".ts.net"


def is_private_host(url: str) -> bool:
    """Whether ``url`` names a host that needs neither TLS nor a key to be trusted with text.

    That is a loopback, RFC 1918 or Tailscale (``100.64.0.0/10``) address, a ``*.ts.net`` name,
    or a single-label name such as ``localhost`` or a compose service. The name is judged as
    written and never resolved; anything else, an unparseable URL included, is public.
    """
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if host.endswith(_TAILNET_SUFFIX):
            return True
        return bool(_SINGLE_LABEL.fullmatch(host)) and not _NUMERIC_HOST.fullmatch(host)
    return any(address in network for network in _PRIVATE_NETWORKS)
