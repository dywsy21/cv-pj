"""Build the course report with the configured WSL pandoc alias."""

import argparse
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urljoin

import fitz


DOCS = Path(__file__).resolve().parents[1] / "docs"
WEB_DOCS = "https://github.com/dywsy21/cv-pj/blob/main/docs/"
FIGURE = re.compile(r"^!\[[^\]\n]*\]\((figures/[^)\n]+)\)\n\n\*图\s+\d+[.．]\s+([^\n]+)\*$", re.M)
TABLE_CAPTION = re.compile(r"^\*表\s+\d+[.．]\s+([^\n]+)\*[ \t]*([^\n]*)$", re.M)
LINK = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\n]+)\)")


def stage_report(directory):
    title, body = (DOCS / "report.md").read_text(encoding="utf-8").split("\n", 1)
    (directory / "figures").mkdir()

    def renderable_figure(match):
        relative = Path(match[1])
        source = DOCS / relative
        if relative.suffix == ".svg":
            relative = relative.with_suffix(".pdf")
            with fitz.open(source) as svg:
                (directory / relative).write_bytes(svg.convert_to_pdf())
        else:
            copyfile(source, directory / relative)

        # The shared profile takes the image alt text as the LaTeX caption.
        caption = match[2].replace("`", "").replace("%", "％").replace("ΔCD", "CD 差").replace("ΔF", "F 差")
        # Keep the image inline so Pandoc does not wrap the shared profile's figure in another figure.
        return f"![{caption}]({relative.as_posix()})\u200b"

    def portable_link(match):
        target = match[2] if match[2].startswith("#") else urljoin(WEB_DOCS, match[2])
        return f"[{match[1]}]({target})"

    def table_caption(match):
        sources = match[2].strip()
        caption = f"Table: {match[1]}"
        return f"{caption}\n\n{sources}" if sources else caption

    body = FIGURE.sub(renderable_figure, body)
    body = TABLE_CAPTION.sub(table_caption, body)
    body = LINK.sub(portable_link, body)
    body = re.sub(r"^(#{2,4} .+)$", r"\1 {-}", body, flags=re.M)
    metadata = f"---\ntitle: {json.dumps(title.removeprefix('# '), ensure_ascii=False)}\nusing_title: true\n---\n"
    caption_style = "\n```{=latex}\n\\captionsetup{labelsep=period}\n```\n"
    staged = directory / "report.md"
    staged.write_text(metadata + caption_style + body, encoding="utf-8")
    return staged


def render(output):
    with TemporaryDirectory(prefix="pcn-course-pandoc-") as temporary:
        staged = stage_report(Path(temporary))
        subprocess.run(["zsh", "-ic", 'pandoc "$1"', "zsh", str(staged)], check=True)
        copyfile(staged.with_suffix(".pdf"), output)
    print(f"Course report saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS / "report.pdf")
    render(parser.parse_args().output)


if __name__ == "__main__":
    main()
