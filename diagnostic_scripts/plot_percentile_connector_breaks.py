"""Make extra 10-dot PDFs with wavy or neutral dotted baseline connectors."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from plot_cascode_analog_comparison import ROOT, plot_styled_percentiles


def generate(source, output, connector_style="wavy"):
    output.mkdir(parents=True, exist_ok=True)
    wavy = connector_style == "wavy"
    suffix = "wavy_break" if wavy else "gray_dotted_connector"
    paths = []
    for classes in (10, 100):
        for variant in ("no_bnrecal", "bnrecal"):
            for mode in ("absolute", "relative"):
                metadata = json.loads((source / f"CiFAIR{classes}" / "percentiles"
                                       / variant / mode / "plot_sources.json").read_text())
                series = [dict(label=s["label"], model="PCN" if s["label"].startswith("PCN") else "WRN",
                               directory=Path(s["source"]), color=s["color"], linestyle=s["linestyle"])
                          for s in metadata["series"]]
                ideals = {s["model"]: m["ideal_accuracy_percent"]
                          for s, m in zip(series, metadata["series"])}
                with tempfile.TemporaryDirectory(prefix="percentile-wavy-") as temp:
                    folder = Path(temp)
                    plot_styled_percentiles(series, folder, ideals,
                                            metadata["relative_accuracy_reference_percent"],
                                            f"CiFAIR-{classes}", 10, connector_break=wavy,
                                            neutral_connector=not wavy)
                    destination = output / f"CiFAIR{classes}_{variant}_{mode}_10dots_{suffix}.pdf"
                    source_name = "descending_corner_percentiles_10_dots" + ("_wavy_break" if wavy else "")
                    shutil.copyfile(folder / f"{source_name}.pdf",
                                    destination)
                    paths.append(destination)
    archive = output.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as stream:
        for path in paths:
            stream.add(path, arcname=path.name)
    print(f"{len(paths)} PDFs; flat PDF-only archive: {archive}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=ROOT / "results/cascode_analog_pcn96_wrn27_plots_20261117")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/cascode_percentiles_10dots_wavy_break_20261117")
    parser.add_argument("--connector-style", choices=("wavy", "gray_dotted"), default="wavy")
    args = parser.parse_args()
    generate(args.source, args.output, args.connector_style)
