"""Tile four existing vector PDFs: dataset columns and PCN/WRN rows."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/cascode_analog_aligned_figures_20261117"


def combine():
    sources = [(row, column, FOLDER / f"CiFAIR{classes}_{model}_errorbars.pdf")
               for row, model in enumerate(("PCN96", "WRN"))
               for column, classes in enumerate((10, 100))]
    output = FOLDER / "CiFAIR10_100_PCN96_WRN_errorbars_2x2.pdf"
    with tempfile.TemporaryDirectory(prefix="cifair-errorbars-") as temp:
        panels = []
        for index, (row, column, path) in enumerate(sources):
            eps = Path(temp) / f"panel{index}.eps"
            subprocess.run(["pdftops", "-f", "1", "-l", "1", "-eps",
                            str(path), str(eps)], check=True)
            content = eps.read_bytes()
            match = re.search(rb"%%HiResBoundingBox: ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", content)
            bounds = tuple(map(float, match.groups()))
            panels.append((row, column, bounds, content))
        width, gap, margin = 1152., 12., 6.
        cell_width = (width-2*margin-gap)/2
        scale = cell_width / max(b[2]-b[0] for _, _, b, _ in panels)
        cell_height = scale * max(b[3]-b[1] for _, _, b, _ in panels)
        height = 2*cell_height + gap + 2*margin
        parts = [f"%!PS-Adobe-3.0\n<< /PageSize [{width} {height}] >> setpagedevice\n".encode()]
        for row, column, bounds, content in panels:
            x = margin + column*(cell_width+gap)
            y = margin + (1-row)*(cell_height+gap)
            parts.append((f"/panelSave save def\ngsave\n{x} {y} translate\n"
                          f"{scale} {scale} scale\n{-bounds[0]} {-bounds[1]} translate\n"
                          "/showpage {} def\n%%BeginDocument: panel.eps\n").encode())
            parts.extend([content, b"\n%%EndDocument\ngrestore\npanelSave restore\n"])
        parts.append(b"showpage\n%%EOF\n")
        ps = Path(temp) / "combined.ps"
        ps.write_bytes(b"".join(parts))
        subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE",
                        "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5",
                        "-dAutoRotatePages=/None", f"-sOutputFile={output}", str(ps)], check=True)
    print(output)


if __name__ == "__main__":
    combine()
