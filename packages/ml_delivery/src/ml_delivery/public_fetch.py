"""The registered public archives: download, verify, and tell the failures apart.

Every archive is pinned by SHA-256. A file is used only after its bytes match
the pin, and a caller can tell three failures apart:

- :class:`SourceMissingError`: the file is not there and no download was asked for;
- :class:`SourceUnavailableError`: the source could not be reached;
- :class:`SourceDigestError`: bytes exist and are not the pinned ones.

A source URL that is not https, or a redirect away from https, is refused with
the client's own ``ValueError`` before any byte is saved: it is a wrong
registration, not one of the three.

Downloads go through the shared :class:`ml_http.HTTPClient`: https only, every
redirect hop https to https, the body streamed to disk under the registered
size bound, and a circuit breaker per host.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml_adapters.snapshots import sha256_file
from ml_http import HTTPClient, HTTPClientError, ResponseTooLargeError, RetryPolicy, UrllibTransport

from .electricity import UCI_SHA256, UCI_URL
from .public_data import BANK_SHA256, BANK_URL, BIKE_SHA256, BIKE_URL


@dataclass(frozen=True)
class PublicSource:
    """One registered archive: where it comes from and the bytes it must have."""

    dataset: str
    filename: str
    url: str
    sha256: str
    max_bytes: int


SOURCES: dict[str, PublicSource] = {
    "bank": PublicSource("bank", "bank-marketing.zip", BANK_URL, BANK_SHA256, 5_000_000),
    "bike": PublicSource("bike", "bike-sharing.zip", BIKE_URL, BIKE_SHA256, 5_000_000),
    "electricity": PublicSource(
        "electricity", "electricityloaddiagrams20112014.zip", UCI_URL, UCI_SHA256, 350_000_000
    ),
    # Gozali, S. (2025). B2B FMCG data. Zenodo. doi 10.5281/zenodo.17802079 (CC BY 4.0).
    "fmcg": PublicSource(
        "fmcg",
        "zenodo-b2b-fmcg.xlsx",
        "https://zenodo.org/records/17802079/files/dataset_final%20(1).xlsx?download=1",
        "de292758d8e422f4e4427f47b0ffb4b59b7ca854f7f2bb95cb7b36b5312d8a71",
        160_000_000,
    ),
}


@dataclass(frozen=True)
class PublicBundle:
    """Several registered files that make up one dataset, kept together in one folder."""

    dataset: str
    folder: str
    files: tuple[PublicSource, ...]

    def __post_init__(self) -> None:
        """Refuse a bundle whose names could leave the folder or make its digest ambiguous."""
        names = [file.filename for file in self.files]
        plain = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
        if not names or len(set(names)) != len(names):
            raise ValueError("a bundle needs at least one file, each under its own name")
        if not all(plain.fullmatch(name) for name in (self.folder, *names)):
            raise ValueError("a bundle's folder and file names are plain names, without separators")

    @property
    def sha256(self) -> str:
        """One digest for the whole bundle: of each file's name and SHA-256, in name order."""
        lines = sorted(f"{file.filename}\t{file.sha256}\n" for file in self.files)
        return hashlib.sha256("".join(lines).encode()).hexdigest()


#: The Leadforge release the tables come from (leadforge-dev/leadforge-datasets, MIT, synthetic).
LEADFORGE_REVISION = "39ebe8c9e6cf25fe33a003662e18557b4de55142"
_LEADFORGE_URL = (
    "https://raw.githubusercontent.com/leadforge-dev/leadforge-datasets/"
    f"{LEADFORGE_REVISION}/releases/v0.1.0-alpha/intermediate/tables/"
)
#: The tables a benchmark reads, each with its SHA-256. The same pins are in
#: ``gtm_adapters/public_sources.json``, which this package may not import; a test holds
#: the two equal.
_LEADFORGE_TABLES = (
    ("accounts", "79d8ed63bac16a3654c3c1fa15564a1040b6cea4dd3cb15d4f9aa0fe22a54d21"),
    ("contacts", "51657ae49a1299304a60bb831e8a06f1d60e7fd30412e2d85cd51068b0f110c3"),
    ("leads", "7a4bf1b7afeb54e0b8d74b7f89b309ceee83455f734ca67f59e94e32d430fa95"),
    ("touches", "bf9c99a51531a166df13f0d64681c5d504de6be5d97a4c68973683376733098c"),
    ("sessions", "e3322c882e26a955ef67d80b2693fb73452be3e1584332626a766352768757f6"),
    ("sales_activities", "3c863a93e042d3ed77881b4968d74f37a357bdb61024e4151c34ea3c4bb8d7ae"),
    ("opportunities", "b9ca06e6066f288b5472cbb47990baa581ffd9c1d7cee77cc834f862496d3540"),
)

BUNDLES: dict[str, PublicBundle] = {
    "leadforge": PublicBundle(
        "leadforge",
        "leadforge",
        tuple(
            PublicSource(
                "leadforge", f"{name}.parquet", f"{_LEADFORGE_URL}{name}.parquet", digest, 2_000_000
            )
            for name, digest in _LEADFORGE_TABLES
        ),
    ),
}


class SourceMissingError(FileNotFoundError):
    """A registered archive is not on disk and no download was asked for."""


class SourceUnavailableError(OSError):
    """A registered source could not be reached, so nothing was downloaded."""


class SourceDigestError(ValueError):
    """Bytes on disk or from a download are not the registered ones."""


def default_client() -> HTTPClient[Any]:
    """A client for archive downloads: a long deadline, two retries before any byte."""
    return HTTPClient(
        UrllibTransport(), retry=RetryPolicy(max_retries=2, deadline=1800.0, backoff_base=1.0)
    )


def require_https(url: str) -> str:
    """Return ``url`` if it is an ``https`` URL with a host.

    The client allows plain http to loopback hosts (local fakes); registered
    sources must be https, so each one is checked before a request is made.

    Raises:
        ValueError: the URL is not https or has no host.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"source URL must be https with a host: {url!r}")
    return url


def verified_archive(source: PublicSource, directory: Path) -> Path:
    """The path of ``source``'s archive in ``directory``, after checking its bytes.

    Raises:
        SourceMissingError: the file is not there.
        SourceDigestError: the file is there with other bytes.
    """
    target = directory / source.filename
    if not target.exists():
        raise SourceMissingError(
            f"{target} is not there; download it with: "
            f"python scripts/fetch_public_data.py --datasets {source.dataset} "
            f"--directory {directory}"
        )
    if target.stat().st_size > source.max_bytes or sha256_file(target) != source.sha256:
        raise SourceDigestError(f"{target} does not match the registered source digest")
    return target


def fetch_archive(
    source: PublicSource,
    directory: Path,
    *,
    client: HTTPClient[Any] | None = None,
    check_url: Callable[[str], str] = require_https,
) -> Path:
    """Download ``source`` into ``directory`` unless a verified copy is there.

    ``check_url`` is the rule a source URL must pass; tests that serve a fake
    from loopback http replace it.

    The body is streamed to a temporary file, checked against the pin, and
    only then linked to its final name, so a partial or wrong download never
    has the registered file name.

    Raises:
        ValueError: the registered URL is not https, or the source redirects away from https.
        SourceUnavailableError: the source could not be reached.
        SourceDigestError: the existing file or the download has other bytes,
            or the download is larger than the registered bound.
    """
    url = check_url(source.url)
    target = directory / source.filename
    if target.exists():
        return verified_archive(source, directory)
    directory.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".download-", dir=directory)
    path = Path(temporary)
    try:
        digest = hashlib.sha256()
        with os.fdopen(descriptor, "wb") as output:

            def write(chunk: bytes) -> None:
                """Hash and save one chunk of the body."""
                digest.update(chunk)
                output.write(chunk)

            try:
                response = (client or default_client()).get(
                    url, sink=write, max_bytes=source.max_bytes, timeout=60.0
                )
                response.raise_for_status()
            except ResponseTooLargeError as error:
                raise SourceDigestError(
                    f"{source.dataset}: the download is larger than the registered "
                    f"{source.max_bytes} bytes"
                ) from error
            except ValueError:
                raise
            except HTTPClientError as error:
                raise SourceUnavailableError(
                    f"{source.dataset}: {url} could not be downloaded ({error})"
                ) from error
            output.flush()
            os.fsync(output.fileno())
        if digest.hexdigest() != source.sha256:
            raise SourceDigestError(
                f"{source.dataset}: the download does not match the registered source digest"
            )
        # Create-only: another successful downloader must never be overwritten.
        try:
            os.link(path, target)
        except FileExistsError:
            verified_archive(source, directory)
        return target
    finally:
        path.unlink(missing_ok=True)


def verified_bundle(bundle: PublicBundle, directory: Path) -> dict[str, Path]:
    """The verified files of ``bundle`` under ``directory``, by file name.

    Every file is checked before anything is returned, and wrong bytes are
    reported before a missing file: a bundle is used whole or not at all. The
    caller reads these paths only; other files in the folder were not checked.

    Raises:
        SourceDigestError: a file is there with other bytes.
        SourceMissingError: a file is not there.
    """
    folder = directory / bundle.folder
    found: dict[str, Path] = {}
    missing: list[str] = []
    for file in bundle.files:
        try:
            found[file.filename] = verified_archive(file, folder)
        except SourceMissingError:
            missing.append(file.filename)
    if missing:
        raise SourceMissingError(
            f"{folder} does not hold {', '.join(missing)}; download the "
            f"{bundle.dataset} files (the command's --download option)"
        )
    return found


def fetch_bundle(
    bundle: PublicBundle,
    directory: Path,
    *,
    client: HTTPClient[Any] | None = None,
    check_url: Callable[[str], str] = require_https,
) -> dict[str, Path]:
    """Download every file of ``bundle`` that is not there, then check the whole bundle.

    The files already there are checked first, so wrong bytes stop the run
    before any request is made.

    Raises:
        ValueError: a registered URL is not https, or a source redirects away from https.
        SourceUnavailableError: a file could not be downloaded.
        SourceDigestError: an existing file or a download has other bytes.
    """
    folder = directory / bundle.folder
    absent = []
    for file in bundle.files:
        try:
            verified_archive(file, folder)
        except SourceMissingError:
            absent.append(file)
    shared = client or default_client()
    for file in absent:
        fetch_archive(file, folder, client=shared, check_url=check_url)
    return verified_bundle(bundle, directory)
