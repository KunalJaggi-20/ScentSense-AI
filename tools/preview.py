"""Bundle the predictor as a single offline HTML file, outside the site folder."""

import base64
from pathlib import Path
import re
import sys

DIST = Path(__file__).resolve().parents[1] / "dist"


def bundle():
    html = (DIST / "index.html").read_text(encoding="utf-8")
    css = (DIST / "styles.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="styles.css">', f"<style>{css}</style>")
    for asset, mime in (("mark.svg", "image/svg+xml"), ("botanical.webp", "image/webp"),
                        ("notes.webp", "image/webp")):
        path = f"assets/{asset}"
        encoded = base64.b64encode((DIST / path).read_bytes()).decode("ascii")
        html = html.replace(path, f"data:{mime};base64,{encoded}")

    # Inline scripts don't respect defer. Move them after their DOM elements.
    tag = re.compile(r'<script defer src="([\w.-]+)"></script>')
    scripts = []
    for src in tag.findall(html):
        code = (DIST / src).read_text(encoding="utf-8").replace("</script", r"<\/script")
        scripts.append(f"<script>{code}</script>")
    return tag.sub("", html).replace("</body>", "\n".join(scripts) + "\n</body>")


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else DIST.parent / "ScentSense-Preview.html"
    if output.suffix.lower() != ".html" or output.resolve().is_relative_to(DIST):
        raise SystemExit("Choose an HTML file outside dist.")
    output.write_text(bundle(), encoding="utf-8")
    print(output.resolve())
