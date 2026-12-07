import json
from math import nan
from pathlib import Path

import matplotlib.pyplot as plt

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import read_results
from variational_tensor_network.plots._utils import finish_plot
from variational_tensor_network.plots.observables import style_for_D

show_fig = True
save_fig = False


def plot_correlation_length(curves: dict[int, dict[float, dict[str, float | None]]], mag_curves: dict[int, dict[float, float]], *, direction: str, show: bool = False, output_path: Path | None = None) -> None:
    fig, (ax_mag, ax_xi) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    for D, by_field in sorted(curves.items()):
        marker, color = style_for_D(D)
        fields = sorted(by_field)
        magnetizations = [mag_curves[D][h] for h in fields]
        ax_mag.plot(fields, magnetizations, marker=marker, color=color, ms=4, label=f"D={D}")
        for cut, marker in enumerate(("o", "x")):
            channel = f"{direction}{cut}"
            values = [by_field[h][channel] for h in fields]
            ax_xi.plot(fields, [nan if value is None else value for value in values], marker=marker, ms=5, color=color, markerfacecolor="none", label=f"D={D}, {channel}")
    ax_mag.set_ylabel(r"$m_z/m_{\rm sat}$")
    ax_xi.set(xlabel=r"$h$", ylabel=rf"$1/\xi_{direction}$")
    ax_mag.legend()
    ax_xi.legend(ncols=2)
    for ax in (ax_mag, ax_xi):
        ax.grid(alpha=0.3)
    finish_plot(fig, show=show, output_path=output_path)

def main() -> None:
    root = find_project_root(__file__)
    settings, data_dir = read_results(root)
    selected_D = settings["plot"].get("D")
    curves = {}
    mag_curves = {}
    for path in sorted((data_dir / "ctmrg").glob("*/scan.json")):
        scan = json.loads(path.read_text(encoding="utf-8"))
        point = scan["point"]
        D = point["D"]
        if scan["status"] != "converged" or scan.get("sweep_direction") is not None:
            continue
        if point["tiling"] != "abcd" or (selected_D is not None and D not in selected_D):
            continue
        record = scan.get("correlation_length")
        if record is None or record["width"] != 0:
            continue
        h = point["parameters"]["h"]
        by_field = curves.setdefault(D, {})
        if h in by_field:
            raise ValueError(f"Multiple correlation measurements for D={D}, h={h:g}")
        by_field[h] = record["inverse"]
        mag_curves.setdefault(D, {})[h] = scan["m_z_over_m_sat"]
    if not curves:
        raise SystemExit(f"No saved correlation lengths in {data_dir}.")
    output_dir = data_dir / "figures" / "correlation_length"
    for direction in ("x", "y"):
        name = f"{data_dir.name}_inverse_correlation_length_{direction}"
        output_path = output_dir / name if save_fig else None
        plot_correlation_length(curves, mag_curves, direction=direction, show=show_fig, output_path=output_path)



if __name__ == "__main__":
    main()
