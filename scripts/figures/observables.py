"""Plot magnetization curves from saved CTMRG scan summaries."""

import json
from math import isfinite, nan

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import read_results
from variational_tensor_network.plots._utils import field_plot_name
from variational_tensor_network.plots.observables import plot_energy_and_magnetization, plot_field_sweep, plot_observable


def main() -> None:
    show_fig = True
    save_fig = True
    
    root = find_project_root(__file__)
    settings, data_dir = read_results(root)
    plot = settings["plot"]
    plot_mode = plot["mode"]
    scan_mode = plot["scan"]
    if scan_mode not in ("independent", "continuation", "overlay"):
        raise ValueError("plot.scan must be independent, continuation, or overlay.")
    continuation = scan_mode in ("continuation", "overlay")
    overlay = (scan_mode == "overlay")
    suffix = "_overlay" if overlay else ""
    OBSERVABLES = {"energy": ("energy_per_spin", r"$E/N_{\mathrm{spins}}$"), "magnetization": ("m_z_over_m_sat", r"$m_z/m_{\mathrm{sat}}$")}
    selected_observables = {
        "separate": ("energy", "magnetization"),
        "energy": ("energy",),
        "magnetization": ("magnetization",),
        "combined": ("energy", "magnetization"),
    }[plot_mode]
    combined = (plot_mode == "combined")
    curves_by_observable = {}
    scans = []
    selected_D = plot.get("D")
    if continuation and (selected_D is None or len(selected_D) != 1):
        raise ValueError("Set one D in results.toml for a continuation plot.")
    directions = {"up", "down"} if continuation else {None}
    if overlay:
        directions.add(None)
    for path in sorted((data_dir / "ctmrg").glob("*/scan.json")):
        scan = json.loads(path.read_text(encoding="utf-8"))
        if scan.get("sweep_direction") in directions and (selected_D is None or scan["point"]["D"] in selected_D):
                scans.append((path, scan))
    if not scans:
        raise SystemExit(f"No CTMRG results matching the selection in {data_dir}.")
    models = {(point["model"], point["tiling"], tuple(sorted((key, value) for key, value in point["parameters"].items() if key != "h"))) for _, scan in scans for point in (scan["point"],)}
    if len(models) != 1:
        raise ValueError("The selected results contain different models, tilings or couplings.")
    model_name, tiling_name, coupling_items = models.pop()
    couplings = dict(coupling_items)
    D_values = sorted({scan["point"]["D"] for _, scan in scans})
    for observable in selected_observables:
        value_key, ylabel = OBSERVABLES[observable]
        curves: dict[int, dict[float, float]] = {D: {} for D in D_values}
        curves_by_direction = {direction: {} for direction in directions}
        for path, scan in scans:
            direction = scan.get("sweep_direction")
            D = scan["point"]["D"]
            h = scan["point"]["parameters"]["h"]
            curve = curves_by_direction[direction] if continuation else curves[D]
            value = scan.get(value_key)
            if scan["status"] != "converged" or value is None or not isfinite(value):
                print(f"D={D} | h={h:.10g} | status={scan['status']} | {value_key}={value}")
                for attempt in scan["attempts"]:
                    print(f"  chi={attempt['chi']} | CTMRG={attempt['ctmrg_status']}")
                print(f"  Summary: {path}")
                curve.setdefault(h, nan)
                continue
            if h in curve and isfinite(curve[h]):
                raise ValueError(f"Multiple converged scans for D={D}, h={h:g} ({path})")
            curve[h] = value
        if continuation:
            sweep_curves = {direction: sorted(curve.items(), reverse=(direction == "down")) for direction, curve in curves_by_direction.items()}
            if not any(isfinite(m) for points in sweep_curves.values() for _, m in points):
                raise SystemExit("No CTMRG measure converged for the sweep at D=2.")
            if combined:
                curves_by_observable[observable] = sweep_curves
                continue
            name = field_plot_name(model_name, tiling_name, couplings, D_values, sweep_curves.values(), observable=f"{observable}{suffix}", continuation=True)
            output_path = (data_dir / "figures" / observable / name if save_fig else None)
            plot_field_sweep(sweep_curves, D=D, ylabel=ylabel, show=show_fig, output_path=output_path)
            continue
        curves_by_D: dict[int, list[tuple[float, float]]] = {}
        for D, curve in curves.items():
            if not any(isfinite(m) for m in curve.values()):
                print(f"D={D}: no converged scan for these parameters.")
                continue
            curves_by_D[D] = sorted((h, m) for h, m in curve.items() if isfinite(m))
        if not curves_by_D:
            raise SystemExit("No magnetization curve to plot. Check the filters and data/ctmrg/.")
        if combined:
            curves_by_observable[observable] = curves_by_D
            continue
        coupling_labels = [f"{key}={value}" for key, value in sorted(couplings.items())]
        name = field_plot_name(model_name, tiling_name, couplings, curves_by_D.keys(), curves_by_D.values(), observable=observable)
        title = f"{model_name} | {tiling_name} | {', '.join(coupling_labels)}"
        output_path = (data_dir / "figures" / observable / name if save_fig else None)
        plot_observable(curves_by_D, ylabel=ylabel, title=title,show=show_fig, output_path=output_path)
    if combined:
        energy_curves = curves_by_observable["energy"]
        magnetization_curves = curves_by_observable["magnetization"]
        points_by_group = {}
        for curves in (energy_curves, magnetization_curves):
            for group, points in curves.items():
                points_by_group.setdefault(group, {}).update((h, value) for h, value in points if isfinite(value))
        name = field_plot_name(model_name, tiling_name, couplings, D_values if continuation else points_by_group, (points.items() for points in points_by_group.values()), observable="energy_magnetization", continuation=continuation)
        output_path = data_dir / "figures" / "energy_magnetization" / name if save_fig else None
        plot_energy_and_magnetization(energy_curves, magnetization_curves, D=D_values[0] if continuation else None, continuation=continuation, show=show_fig, output_path=output_path)


if __name__ == "__main__":
    main()
