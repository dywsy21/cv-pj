"""Render the repository's Markdown course report as an A4 PDF."""

import argparse
import html
from pathlib import Path
import re
from urllib.parse import urljoin

from markdown import Markdown
from markdown.extensions.toc import slugify_unicode
from weasyprint import CSS, HTML


DOCS = Path(__file__).resolve().parents[1] / "docs"
WEB_DOCS = "https://github.com/dywsy21/cv-pj/blob/main/docs/"


def render(output):
    markdown = Markdown(extensions=["tables", "toc"],
                        extension_configs={"toc": {"slugify": slugify_unicode}})
    body = markdown.convert((DOCS / "report.md").read_text(encoding="utf-8"))
    body = re.sub(r"<p>(<img\b[^>]+>)</p>\s*<p><em>(图 [^\n]+?)</em></p>",
                  r"<figure>\1<figcaption>\2</figcaption></figure>", body)

    def portable_link(match):
        href = html.unescape(match[1])
        target = href if href.startswith("#") else urljoin(WEB_DOCS, href)
        return f'href="{html.escape(target, quote=True)}"'

    body = re.sub(r'href="([^\"]+)"', portable_link, body)
    title = "作业九 · 基于深度学习的三维点云补全"
    document = f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title><body>{body}</body></html>'
    HTML(string=document, base_url=DOCS).write_pdf(output, stylesheets=[CSS(filename=DOCS / "report-print.css")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS / "report.pdf")
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
