"""Build the course report with the configured WSL pandoc alias."""

import argparse
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

import fitz


DOCS = Path(__file__).resolve().parents[1] / "docs"
FIGURE = re.compile(r"^!\[[^\]\n]*\]\((figures/[^)\n]+)\)\n\n\*图\s+\d+[.．]\s+([^\n]+)\*$", re.M)


def stage_report(directory):
    body = (DOCS / "report.md").read_text(encoding="utf-8")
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
        caption = match[2].replace("`", "").replace("%", "％")
        # Keep the image inline so Pandoc does not wrap the shared profile's figure in another figure.
        return f"![{caption}]({relative.as_posix()})\u200b"

    body = FIGURE.sub(renderable_figure, body)
    body = re.sub(r"^(#{1,4} .+)$", r"\1 {-}", body, flags=re.M)
    caption_style = (
        "```{=latex}\n"
        "\\captionsetup{labelsep=period,skip=5pt}\n"
        "\\setlength{\\intextsep}{8pt}\n"
        "```\n\n"
    )
    staged = directory / "report.md"
    staged.write_text(caption_style + body, encoding="utf-8")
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
