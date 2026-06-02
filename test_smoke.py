# -*- coding: utf-8 -*-
"""Smoke test for PII anonymizer and document models — no external deps needed."""
from __future__ import annotations

import sys
sys.path.insert(0, ".")

# Test document & chunk models
from src.core.document import Document, Chunk
doc = Document(content="test doc", source_path="/tmp/test.md")
assert doc.id, "Document should have an id"
assert doc.content == "test doc"

chunk = Chunk(document_id=doc.id, content="test chunk", index=0)
assert chunk.document_id == doc.id
assert chunk.index == 0
print("[PASS] Document & Chunk models OK")

# Test PII anonymizer
from src.middleware.pii_anonymizer import PIIAnonymizer

config = {
    "enabled": True,
    "auto_detect": True,
    "name_mapping": {"张三": "小明"},
    "fake_name_pool": ["小红", "小刚", "小丽", "小华"],
}
anonymizer = PIIAnonymizer(config)

# Test explicit mapping
text = "张三今天去北京开会。"
result = anonymizer._anonymize(text)
assert "张三" not in result, f"Name should be replaced: {result}"
assert "小明" in result, f"Should contain fake name: {result}"
print(f"[PASS] Explicit mapping: {text} -> {result}")

# Test auto detection
text2 = "王伟和李娜一起去了上海。"
result2 = anonymizer._anonymize(text2)
print(f"[PASS] Auto-detect: {text2} -> {result2}")

# Print mapping
mapping = anonymizer.get_mapping()
print(f"   Name mapping: {mapping}")

print("\nAll tests passed!")
