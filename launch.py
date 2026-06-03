#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-click launcher for the RAG Knowledge Base.

Double-click this file or run:
    python launch.py

It will:
    1. Check & install dependencies
    2. Load API key from .env
    3. Start the Flask web server
    4. Open your browser
"""

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
RESET = "\033[0m"
BOLD = "\033[1m"


def print_step(step: str, msg: str) -> None:
    print(f" {CYAN}[{step}]{RESET} {msg}")


def print_ok(msg: str) -> None:
    print(f"   {GREEN}OK{RESET} {msg}")


def print_err(msg: str) -> None:
    print(f"   {RED}FAIL{RESET} {msg}")


def check_python() -> bool:
    print_step("1/4", "Checking Python...")
    ver = sys.version_info
    if ver.major >= 3 and ver.minor >= 8:
        print_ok(f"Python {ver.major}.{ver.minor}.{ver.micro}")
        return True
    print_err(f"Python {ver.major}.{ver.minor} is too old. Need 3.8+")
    return False


def install_deps() -> bool:
    print_step("2/4", "Checking dependencies...")
    required = [
        "flask", "flask_cors", "chromadb", "openai",
        "sentence_transformers", "pyyaml", "rank_bm25", "rich", "numpy",
    ]
    missing = []
    for pkg in required:
        pkg_module = pkg.replace("-", "_")
        try:
            __import__(pkg_module)
        except ImportError:
            missing.append(pkg)

    if not missing:
        print_ok("All dependencies ready")
        return True

    print(f"   {YELLOW}Installing {len(missing)} missing packages...{RESET}")
    print(f"   This may take a few minutes on first run.\n")

    cmd = [sys.executable, "-m", "pip", "install", "-q"] + missing
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print_err(f"Installation failed:\n{result.stderr[-500:]}")
        return False

    print_ok("Dependencies installed")
    return True


def load_api_key() -> bool:
    print_step("3/4", "Loading API Key...")
    env_file = PROJECT_ROOT / ".env"

    if env_file.exists():
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v:
                        os.environ[k] = v
                        if "KEY" in k.upper():
                            masked = v[:15] + "..." if len(v) > 15 else v
                            print_ok(f"Loaded {k}={masked}")
                        else:
                            print_ok(f"Loaded {k}={v}")
            return True
        except Exception as e:
            print_err(f"Failed to read .env: {e}")
            return False
    else:
        print(f"   {YELLOW}No .env file found, using system environment{RESET}")
        if "DEEPSEEK_API_KEY" in os.environ:
            print_ok("Found DEEPSEEK_API_KEY in environment")
            return True
        elif "OPENAI_API_KEY" in os.environ:
            print_ok("Found OPENAI_API_KEY in environment")
            return True
        else:
            print_err("No API key found! Please create a .env file.")
            return False


def launch() -> None:
    print_step("4/4", "Starting web server...")
    print()
    print(f" {BOLD}{'='*55}{RESET}")
    print(f" {BOLD}  RAG Knowledge Base{RESET}")
    print(f" {BOLD}  http://localhost:7860{RESET}")
    print(f" {BOLD}  Press Ctrl+C to stop{RESET}")
    print(f" {BOLD}{'='*55}{RESET}")
    print()

    try:
        from src.web.flask_server import main
        main()
    except ImportError as e:
        print_err(f"Cannot import Flask server: {e}")
        print(f"   {YELLOW}Make sure you're running from the project root.{RESET}")
        sys.exit(1)


def main():
    print()
    print(f" {BOLD}{GREEN}  RAG Knowledge Base - Launcher{RESET}")
    print(f" {BOLD}  {PROJECT_ROOT.name}{RESET}")
    print()

    if not check_python():
        input("Press Enter to exit...")
        sys.exit(1)

    if not install_deps():
        input("Press Enter to exit...")
        sys.exit(1)

    if not load_api_key():
        input("Press Enter to exit...")
        sys.exit(1)

    launch()


if __name__ == "__main__":
    main()
