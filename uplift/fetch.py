"""Download the Hillstrom MineThatData e-mail challenge file from its original public source."""
from __future__ import annotations

import urllib.request
from pathlib import Path

try:  # Norton-style TLS interception on some Windows machines
    import truststore

    truststore.inject_into_ssl()
except Exception:  # pragma: no cover
    pass

URL = ("http://www.minethatdata.com/"
       "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv")
RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "hillstrom.csv"


def fetch(force: bool = False) -> Path:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    if RAW.exists() and not force:
        return RAW
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        RAW.write_bytes(r.read())
    return RAW


if __name__ == "__main__":
    print(fetch())
