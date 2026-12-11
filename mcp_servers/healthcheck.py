"""Container health check for a Streamable HTTP MCP endpoint."""

import sys
import urllib.request
from collections.abc import Callable
from urllib.error import HTTPError


def check_url(url: str, opener: Callable[[str], object] = urllib.request.urlopen) -> bool:
    """Return true when the endpoint is reachable (405/406 are expected for GET)."""
    try:
        opener(url)
    except HTTPError as error:
        return error.code in {405, 406}
    except OSError:
        return False
    return True


def main() -> int:
    if len(sys.argv) != 2:
        return 2
    return 0 if check_url(sys.argv[1]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
