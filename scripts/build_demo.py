"""Inject the default instance into demo/template.html -> demo/index.html.

Run from the repo root:  python scripts/build_demo.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cinema import default_instance  # noqa: E402

data = json.dumps(default_instance().to_dict(), ensure_ascii=False)
html = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
html = html.replace("/*INSTANCE_JSON*/null", data)
(ROOT / "demo" / "index.html").write_text(html, encoding="utf-8")
print("demo/index.html written")
