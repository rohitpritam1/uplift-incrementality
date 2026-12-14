"""Download the Hillstrom MineThatData e-mail challenge file from its original public source.

The file is checked against a fixed SHA-256 after download (and when an existing local copy is reused),
so a changed or corrupted file is caught instead of silently used.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

try:  # use the system certificate store (helps where TLS is intercepted)
    import truststore

    truststore.inject_into_ssl()
except Exception:  # pragma: no cover
    pass

NAME = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
# HTTPS is tried first. The original site has historically served plain HTTP only, so HTTP is the fallback.
# Either way the bytes must match SHA256, which is what protects the run.
URLS = (f"https://www.minethatdata.com/{NAME}", f"http://www.minethatdata.com/{NAME}")
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
SIZE = 3_964_977
RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "hillstrom.csv"


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify(data: bytes, expected: str = SHA256) -> None:
    got = sha256_of(data)
    if got != expected:
        raise ValueError(f"Data check failed: SHA-256 is {got}, expected {expected} ({len(data)} bytes, "
                         f"expected {SIZE}). The source file may have changed. Nothing was used.")


def fetch(force: bool = False) -> Path:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists() and not force:
        verify(RAW.read_bytes())
        return RAW
    last: Exception | None = None
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
        except Exception as e:  # try the next URL
            last = e
            continue
        verify(data)
        RAW.write_bytes(data)
        return RAW
    raise RuntimeError(f"Could not download the data: {last}")


if __name__ == "__main__":
    print(fetch())
