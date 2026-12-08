"""Opt-in SFTP over one caller-supplied stream and one in-memory host-key pin."""

import logging
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import paramiko  # type: ignore[import-untyped]

_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_RAW_KEY_TYPES = (paramiko.Ed25519Key, paramiko.ECDSAKey, paramiko.RSAKey)
_LOG_CHANNEL = f"{__name__}.backend"


class StrictSSHError(RuntimeError):
    """A fixed diagnostic that does not include backend exception details."""


def _ordinary_endpoint(hostname: str, port: int) -> bool:
    return (
        type(hostname) is str
        and len(hostname) <= 253
        and all(_LABEL.fullmatch(label) for label in hostname.split("."))
        and type(port) is int
        and 1 <= port <= 65535
    )


class _SuppliedStream:
    """Keep the stream out of Paramiko's falsey/address-based dial paths."""

    def __init__(self, stream: object) -> None:
        self._stream = stream

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _SingleKeyAuth:
    def __init__(self, username: str, key: paramiko.PKey) -> None:
        self._username = username
        self._key = key

    def authenticate(self, transport: paramiko.Transport) -> None:
        # SSHClient invokes the strategy only after verifying the server key.
        # Bypass legacy auth entirely: some versions probe default key paths
        # after a failed pkey even with look_for_keys=False.
        transport.auth_publickey(self._username, self._key)
        if not transport.is_authenticated():
            raise StrictSSHError("SSH authentication incomplete")


def _close(close: Callable[[], None]) -> None:
    try:
        close()
    except Exception:
        pass
    else:
        return
    raise StrictSSHError("SSH/SFTP cleanup failed")


@contextmanager
def open_strict_sftp(
    *,
    hostname: str,
    port: int,
    username: str,
    pinned_hostname: str,
    pinned_port: int,
    host_key: paramiko.PKey,
    user_key: paramiko.PKey,
    stream: object,
) -> Iterator[paramiko.SFTPClient]:
    """Open and close SFTP, without exposing the SSHClient or dialing a target.

    The caller supplies a connected stream for the exact destination and a
    public key from an independently trusted pin for its bound host and port.
    Once Paramiko has adopted the stream, it closes it with the SSH transport.
    """
    if (
        not _ordinary_endpoint(hostname, port)
        or not _ordinary_endpoint(pinned_hostname, pinned_port)
        or type(username) is not str
        or not _USER.fullmatch(username)
        or stream is None
        or isinstance(stream, (str, bytes, tuple))
    ):
        raise ValueError("invalid strict SSH endpoint or missing transport stream")
    if (
        type(host_key) not in _RAW_KEY_TYPES
        or host_key.can_sign()
        or host_key.public_blob is not None
        or type(user_key) not in _RAW_KEY_TYPES
        or not user_key.can_sign()
        or user_key.public_blob is not None
    ):
        raise ValueError("strict SSH requires one public host key and one in-memory signing key")

    with ExitStack() as closing:
        client = paramiko.SSHClient()
        closing.callback(_close, client.close)
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        # Paramiko uses unbracketed names only for the default port.
        known_host = pinned_hostname if pinned_port == 22 else f"[{pinned_hostname}]:{pinned_port}"
        client.get_host_keys().add(known_host, host_key.get_name(), host_key)

        # Suppress raw backend diagnostics on this dedicated channel only.
        logging.getLogger(_LOG_CHANNEL).disabled = True
        logging.getLogger(f"{_LOG_CHANNEL}.sftp").disabled = True
        client.set_log_channel(_LOG_CHANNEL)

        failure = "SSH connection or authentication failed"
        try:
            client.connect(
                hostname=hostname,
                port=port,
                username=username,
                sock=_SuppliedStream(stream),
                timeout=10,
                banner_timeout=10,
                auth_timeout=10,
                channel_timeout=10,
                auth_strategy=_SingleKeyAuth(username, user_key),
            )
            failure = "SFTP open failed"
            sftp = client.open_sftp()
        except Exception:
            # Raise outside the handler so the raw backend error is not chained.
            pass
        else:
            closing.callback(_close, sftp.close)
            yield sftp
            return
        raise StrictSSHError(failure)
