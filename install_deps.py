"""Download and install all RAG dependencies via urllib (bypasses pip SSL bug).

Usage:
    python install_deps.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

WHEEL_DIR = Path("./wheels")

PACKAGES = [
    "pyyaml",
    "chromadb",
    "sentence-transformers",
    "openai",
    "rich",
    "PyPDF2",
    "click",
]


def pick_wheel(dists: list, py_ver: str) -> str | None:
    """Pick the best wheel URL for the current platform.

    Priority: cp{ver}-win_amd64 > cp{ver}-none-any > none-any > any
    """
    wheels = [d for d in dists if d["packagetype"] == "bdist_wheel"]
    if not wheels:
        return None

    # Preference order
    pref_win = f"cp{py_ver}-win_amd64"
    pref_any = f"cp{py_ver}-none-any"

    for d in wheels:
        u = d["url"]
        if pref_win in u:
            return u
    for d in wheels:
        u = d["url"]
        if pref_any in u:
            return u
    for d in wheels:
        u = d["url"]
        if "none-any" in u:
            return u
    # Last resort: any wheel
    return wheels[0]["url"]


def download_one(pkg: str, py_ver: str) -> Path | None:
    """Download one package wheel. Returns path or None."""
    WHEEL_DIR.mkdir(exist_ok=True)

    print(f"  Fetching metadata: {pkg}...", end=" ", flush=True)
    try:
        url = f"https://pypi.org/pypi/{pkg}/json"
        req = urllib.request.Request(url, headers={"User-Agent": "python/3.8"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        print(f"FAIL (metadata): {e}")
        return None

    latest = data["info"]["version"]
    dists = data["releases"].get(latest, [])

    wheel_url = pick_wheel(dists, py_ver)
    if not wheel_url:
        print(f"FAIL (no wheel for {pkg})")
        return None

    fname = wheel_url.split("/")[-1].split("#")[0]
    dest = WHEEL_DIR / fname

    if dest.exists():
        print(f"OK (cached: {fname[:60]})")
        return dest

    print(f"OK (v{latest})")
    print(f"    Downloading: {fname[:80]}...", end=" ", flush=True)

    try:
        req = urllib.request.Request(wheel_url, headers={"User-Agent": "python/3.8"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            dest.write_bytes(resp.read())
        print(f"OK ({dest.stat().st_size // 1024}KB)")
        return dest
    except Exception as e:
        print(f"FAIL: {e}")
        return None


def install_one(whl: Path) -> bool:
    """Install a single wheel."""
    env = {
        **os.environ,
        "no_proxy": "*", "NO_PROXY": "*",
        "PIP_REQUESTS_CA_BUNDLE": "",
    }
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", str(whl)],
            capture_output=True, text=True, env=env, timeout=120,
        )
        if result.returncode == 0:
            return True
        # Try with deps
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", str(whl)],
            capture_output=True, text=True, env=env, timeout=300,
        )
        return result.returncode == 0
    except Exception:
        return False


def main():
    py_ver = f"{sys.version_info.major}{sys.version_info.minor}"
    print(f"Python {sys.version} | Platform: win_amd64")
    print(f"pip: broken (will use urllib fallback)")
    print(f"Target: {WHEEL_DIR.resolve()}")
    print()

    downloaded = []
    skipped = []

    for pkg in PACKAGES:
        # Check if already installed
        modname = pkg.replace("-", "_").replace(".", "_")
        try:
            __import__(modname)
            print(f"[SKIP] {pkg} (already installed)")
            skipped.append(pkg)
            continue
        except ImportError:
            pass

        whl = download_one(pkg, py_ver)
        if whl:
            downloaded.append(whl)
        else:
            print(f"[FAIL] {pkg} — could not download")

    if not downloaded:
        print(f"\nAll {len(skipped)} packages already installed!")
        return

    print(f"\n{'='*60}")
    print(f"Installing {len(downloaded)} packages...")
    print(f"{'='*60}")

    ok, fail = 0, 0
    for whl in sorted(downloaded):
        name = whl.name[:70]
        print(f"  {name}...", end=" ", flush=True)
        if install_one(whl):
            print("OK")
            ok += 1
        else:
            print("FAIL")
            fail += 1

    print(f"\nDone: {ok} installed, {fail} failed, {len(skipped)} skipped")

    if fail == 0:
        print("All dependencies ready!")
        print("Run: python run.py ingest")


if __name__ == "__main__":
    main()
