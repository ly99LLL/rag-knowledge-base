# -*- coding: utf-8 -*-
"""Run name anonymization on all notes. No mapping file is generated."""
from __future__ import annotations

import sys
sys.path.insert(0, ".")

from src.middleware.smart_anonymizer import SmartAnonymizer
from pathlib import Path

# Config
fake_name_pool = [
    "小明", "小红", "小刚", "小丽", "小华", "小芳", "小宇", "小雪",
    "小军", "小婷", "小伟", "小敏", "小龙", "小燕", "阿杰", "阿玲",
    "阿强", "阿珍", "大壮", "小美", "小石头", "小叶子",
]

config = {
    "enabled": True,
    "auto_detect": True,
    "name_mapping": {},
    "fake_name_pool": fake_name_pool,
}

src_dir = Path("./data/documents")

print(f"Scanning directory: {src_dir}")
print(f"Files found: {len(list(src_dir.glob('**/*.txt')))}")

anonymizer = SmartAnonymizer(config)
name_map = anonymizer.scan_and_build_map(src_dir)

print(f"\nNames detected: {len(name_map)}")
print(f"Anonymizing...")

count = anonymizer.anonymize_directory(src_dir)

print(f"\nAnonymization complete.")
print(f"  Files processed: {count}")
print(f"  Names replaced: {len(name_map)}")
print(f"  No mapping file was saved.")
print(f"  All original names have been permanently replaced in the source files.")
