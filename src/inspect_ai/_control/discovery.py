"""Discovery primitives for the control-channel HTTP server.

Each running eval process writes a per-PID discovery JSON at
``<inspect_data_dir>/control/<pid>.json`` describing its endpoint: an
AF_UNIX socket, or where Python has no Unix sockets (native Windows) a
loopback TCP port plus the token every request to it must carry. CLI clients (``inspect ctl task list``, etc.) read this directory to
enumerate live evals.

The filesystem mechanics (PID-based JSON write with 0600, stale-PID
cleanup, dir 0700) come from :mod:`inspect_ai._util.discovery`; this
module is just the ACP-style schema layer (control-specific dir,
``DiscoveredControlServer`` shape, enumeration with our field
expectations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from inspect_ai._util.appdirs import inspect_data_dir
from inspect_ai._util.discovery import list_alive_discovery_entries

TCP_HOST = "127.0.0.1"
"""The only interface a loopback TCP control server binds or clients connect to."""


def tcp_endpoint(port: int) -> str:
    """The endpoint string for a loopback TCP control server on ``port``."""
    return f"http://{TCP_HOST}:{port}"


def is_tcp_endpoint(endpoint: str | Path) -> bool:
    """Whether ``endpoint`` is a loopback URL rather than an AF_UNIX socket path."""
    return isinstance(endpoint, str) and endpoint.startswith("http://")


def discovery_dir() -> Path:
    """The directory holding per-process control discovery files + default sockets."""
    return inspect_data_dir("control")


def default_socket_path(pid: int) -> Path:
    """Default AF_UNIX socket path for a control server bound by ``pid``."""
    return discovery_dir() / f"{pid}.sock"


def discovery_file_path(pid: int) -> Path:
    """Path to the discovery JSON for a given pid."""
    return discovery_dir() / f"{pid}.json"


@dataclass(frozen=True)
class DiscoveredControlServer:
    """One entry from the control discovery directory.

    Represents one running Inspect process's control endpoint. The
    process may host one ``eval()`` call (run_id populated, eval_set_id
    None) or an entire ``eval_set()`` spanning multiple ``eval()`` calls
    (eval_set_id populated, run_id None — there's no single run_id at
    the eval-set scope).
    """

    pid: int
    socket_path: Path | str
    """The control endpoint: the AF_UNIX socket path, or on platforms
    without Unix sockets the loopback URL (see :func:`is_tcp_endpoint`)."""

    started_at: float
    run_id: str | None = None
    eval_set_id: str | None = None
    token: str | None = field(default=None, repr=False)
    """Bearer token a loopback TCP endpoint requires; ``None`` for AF_UNIX."""

    api_version: int = 0
    """The process's control-API version (``CONTROL_API_VERSION`` at launch).

    ``0`` when the discovery file predates the field — the one-time bootstrap
    default for servers launched before version reporting existed. The CLI
    gates version-dependent client behavior on this pre-flight (see
    ``_PROVENANCE_SINCE`` in ``inspect_ai._cli.ctl``).
    """


def list_discovered_servers() -> list[DiscoveredControlServer]:
    """Enumerate alive control servers from the discovery directory.

    Sorted most-recently-started first. Stale files (dead PID,
    malformed JSON, missing endpoint) are silently skipped.
    """
    results: list[DiscoveredControlServer] = []
    for data in list_alive_discovery_entries(discovery_dir()):
        endpoint = _endpoint(data)
        if endpoint is None:
            continue
        try:
            pid = int(data["pid"])
        except (KeyError, TypeError, ValueError):
            continue
        try:
            started_at = float(data.get("started_at", 0.0))
        except (TypeError, ValueError):
            started_at = 0.0
        run_id_raw = data.get("run_id")
        eval_set_id_raw = data.get("eval_set_id")
        try:
            api_version = int(data.get("api_version", 0))
        except (TypeError, ValueError):
            api_version = 0
        results.append(
            DiscoveredControlServer(
                pid=pid,
                socket_path=endpoint.address,
                token=endpoint.token,
                started_at=started_at,
                run_id=str(run_id_raw) if run_id_raw else None,
                eval_set_id=str(eval_set_id_raw) if eval_set_id_raw else None,
                api_version=api_version,
            )
        )
    results.sort(key=lambda e: e.started_at, reverse=True)
    return results


def control_token(endpoint: str) -> str | None:
    """The token for a loopback TCP ``endpoint``, read from its discovery file."""
    for server in list_discovered_servers():
        if str(server.socket_path) == endpoint:
            return server.token
    return None


class _Endpoint(NamedTuple):
    address: Path | str
    token: str | None


def _endpoint(data: dict[str, Any]) -> _Endpoint | None:
    """Read a discovery entry's endpoint, or ``None`` when it has no usable one.

    A ``tcp`` entry always resolves to :data:`TCP_HOST`, whatever ``host``
    the file names, so a tampered file can't point clients elsewhere.
    """
    if data.get("transport") == "tcp":
        token = data.get("token")
        try:
            port = int(data["port"])
        except (KeyError, TypeError, ValueError):
            return None
        if not isinstance(token, str) or not token or not 0 < port < 65536:
            return None
        return _Endpoint(tcp_endpoint(port), token)
    sock = data.get("socket_path")
    if not sock:
        return None
    return _Endpoint(Path(str(sock)), None)
