"""Check local Markdown links and referenced SVG assets without network access."""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SVG_NS = "{http://www.w3.org/2000/svg}"
LINK = re.compile(r"\]\(([^)\s]+)\)")


def main():
    docs = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]
    assets = set((ROOT / "docs" / "assets").glob("*.svg"))
    references = set()
    errors = []
    for doc in docs:
        source = doc.read_text(encoding="utf-8")
        # Strip fenced code before examining ordinary Markdown link destinations.
        source = re.sub(r"(?ms)^ *(\x60{3,}|~{3,}).*?^ *\1[ \t]*$", "", source)
        for match in LINK.finditer(source):
            link = urlsplit(match.group(1))
            if link.scheme or link.netloc or not link.path:
                continue
            target = (doc.parent / unquote(link.path)).resolve()
            if not target.is_relative_to(ROOT):
                errors.append(f"{doc.relative_to(ROOT)}: link outside repository: {link.path}")
            elif not target.exists():
                errors.append(f"{doc.relative_to(ROOT)}: missing {link.path}")
            elif target in assets:
                references.add(target)
    for asset in sorted(assets):
        try:
            root = ET.parse(asset).getroot()
            if root.tag != SVG_NS + "svg":
                errors.append(f"{asset.relative_to(ROOT)}: not an SVG root")
        except ET.ParseError as exc:
            errors.append(f"{asset.relative_to(ROOT)}: {exc}")
        if asset not in references:
            errors.append(f"{asset.relative_to(ROOT)}: unreferenced SVG")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)
    print(f"Validated {len(docs)} Markdown documents and {len(assets)} referenced SVGs")


if __name__ == "__main__":
    main()
