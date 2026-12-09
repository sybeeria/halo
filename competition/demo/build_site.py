# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown-it-py==4.0.0"]
# ///
"""Build the static Hugging Face Space from the competition writeup and PNGs."""

import argparse
from html import escape
from pathlib import Path
from shutil import copyfile
from urllib.parse import urlsplit

from markdown_it import MarkdownIt

SPACE_URL = "https://huggingface.co/spaces/sybeeria/halo-cad"
LATENCY = "123.849 s cold, 22.068 s warm, 12.438 s for a failed build"
README = Path(__file__).with_name("space") / "README.md"

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Text-to-CAD with Ministral 3 8B on Halo</title>
<style>
  :root { color-scheme: light; color: #182433; background: #f6f8fb; }
  body { margin: 0; font: 1rem/1.65 system-ui, sans-serif; }
  main { max-width: 64rem; margin: auto; padding: 2rem clamp(1rem, 4vw, 3rem) 4rem; }
  h1, h2, h3 { line-height: 1.2; letter-spacing: -.025em; }
  h1 { font-size: clamp(2rem, 5vw, 3.25rem); }
  h2 { margin-top: 2.5rem; }
  a { color: #164e94; text-underline-offset: .18em; }
  img { display: block; max-width: 100%; height: auto; border-radius: .35rem; }
  code { overflow-wrap: anywhere; background: #e9eff6; }
  pre, .table-scroll { overflow-x: auto; background: #fff; border: 1px solid #d2dbe6; border-radius: .35rem; }
  pre { padding: 1rem; }
  pre code { background: transparent; }
  table { width: 100%; border-collapse: collapse; font-size: .875rem; font-variant-numeric: tabular-nums; }
  th, td { padding: .5rem .65rem; border-bottom: 1px solid #d2dbe6; text-align: left; vertical-align: top; }
  th { background: #e9eff6; }
  tr:last-child td { border-bottom: 0; }
  @media (max-width: 42rem) { table { width: max-content; min-width: 100%; } th, td { max-width: 16rem; } }
  #try-it { padding: 1rem; border: 1px solid #d2dbe6; border-radius: .35rem; background: #fff; }
  #try-it h2 { margin: 0; }
  iframe { display: block; width: 100%; height: 62rem; border: 1px solid #d2dbe6; box-sizing: border-box; }
</style>
</head>
<body>
<main>
ARTICLE
</main>
</body>
</html>
"""


def build_site(writeup, gallery, output, ui_url, latency, embed):
    source = writeup.read_text(encoding="utf-8")
    source = source.replace("[TODO: Space URL]", f"<{SPACE_URL}>").replace(
        "[TODO: measured cold/warm latency]", latency
    )

    markdown = MarkdownIt("commonmark").enable("table")
    markdown.renderer.rules["table_open"] = (
        lambda *_: '<div class="table-scroll" role="region" aria-label="Scrollable table" tabindex="0"><table>\n'
    )
    markdown.renderer.rules["table_close"] = lambda *_: "</table></div>\n"
    article = markdown.render(source)

    url = escape(ui_url, quote=True)
    iframe = f'<iframe title="Halo CAD demo" src="{url}" loading="lazy"></iframe>\n' if embed else ""
    try_it = (
        '<section id="try-it">\n<h2>Try it</h2>\n'
        f'<p><a href="{url}" target="_blank" rel="noopener noreferrer">Open the Halo CAD demo</a></p>\n'
        f"{iframe}</section>\n"
    )
    before, heading, after = article.partition("<h2>How to reproduce</h2>")
    if heading:
        article = before + try_it + heading + after
    else:
        article += try_it

    if not any(gallery.glob("*.png")):
        raise ValueError(f"No PNGs found in {gallery}")
    (output / "gallery").mkdir(parents=True, exist_ok=True)
    for media in sorted([*gallery.glob("*.png"), *gallery.glob("*.mp4")]):
        copyfile(media, output / "gallery" / media.name)
    copyfile(README, output / "README.md")
    (output / "index.html").write_text(PAGE.replace("ARTICLE", article), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writeup", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ui-url", required=True)
    parser.add_argument("--latency", default=LATENCY)
    parser.add_argument("--embed", action="store_true", help="Include the interactive UI in a cross-origin iframe.")
    args = parser.parse_args()
    url = urlsplit(args.ui_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        parser.error("--ui-url must be an HTTPS URL without credentials")
    build_site(args.writeup, args.gallery, args.out, args.ui_url, args.latency, args.embed)


if __name__ == "__main__":
    main()
