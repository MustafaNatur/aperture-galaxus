"""Build aperture_Report.pdf (repo root) from technical_report.md: Markdown -> styled A4 HTML -> headless Chrome PDF.
Usage: python docs/report/build.py   (prints the page count; the limit is 6 pages without references)"""

import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@font-face { font-family: "NY"; src: url("../deck/fonts/NewYork.ttf"); }
@page { size: A4; margin: 12mm 14mm 11mm; }
html { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 9pt; line-height: 1.32; color: #111827; }
h1 { font-family: "NY", ui-serif, Georgia, serif; font-weight: 500; font-size: 20pt; margin: 0 0 4pt; letter-spacing: -0.01em; }
h2 { font-family: "NY", ui-serif, Georgia, serif; font-weight: 500; font-size: 13pt; margin: 10pt 0 4pt; padding-bottom: 2pt; border-bottom: 1px solid #d1d5db; color: #2638e8; }
h3 { font-size: 10pt; margin: 8pt 0 3pt; }
h1, h2, h3, h3 + p, h2 + p { break-after: avoid; page-break-after: avoid; }
table, pre, blockquote { break-inside: avoid; }
p, li { margin: 0 0 4pt; }
ul, ol { margin: 0 0 5pt; padding-left: 15pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 7pt; font-size: 8.2pt; page-break-inside: avoid; }
th { text-align: left; border-bottom: 1.2px solid #111827; padding: 2.5pt 4pt; font-weight: 700; }
td { border-bottom: 0.5px solid #e5e7eb; padding: 2.2pt 4pt; vertical-align: top; }
code { font-family: Menlo, Consolas, monospace; font-size: 8pt; background: #f3f4f6; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f3f4f6; padding: 5pt 7pt; font-size: 7.6pt; line-height: 1.3; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { margin: 4pt 0; padding: 3pt 8pt; border-left: 3px solid #2638e8; background: #f3f4fb; font-size: 8.4pt; }
a { color: #2638e8; text-decoration: none; }
"""


def main():
    text = (ROOT / "technical_report.md").read_text()
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><title>aperture — technical report</title><style>{CSS}</style></head><body>{body}</body></html>"
    out_html = ROOT / "docs/report/report.html"
    out_html.write_text(html)
    pdf = ROOT / "aperture_Report.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out_html.as_uri()],
                   check=True, capture_output=True)
    try:
        import pymupdf
        doc = pymupdf.open(pdf)
        pages = doc.page_count
        ref_page = next((i + 1 for i, p in enumerate(doc) if "References" in p.get_text()), None)
        print(f"{pdf.name}: {pages} pages; 'References' starts on page {ref_page}")
    except ImportError:
        print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
