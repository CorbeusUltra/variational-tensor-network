"""Plot chi diagnostics from a saved scan."""

import json
from math import isfinite
from pathlib import Path

import torch

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import read_results
from variational_tensor_network.plots.ctmrg import plot_energy_vs_chi


def read_energy_vs_chi(scan_path: Path) -> dict[int, float]:
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    energies: dict[int, float] = {}
    for attempt in scan["attempts"]:
        if attempt["ctmrg_status"] != "converged":
            continue
        if "energy_per_spin" in attempt:
            energy = attempt["energy_per_spin"]
            if energy is not None and isfinite(energy):
                energies[attempt["chi"]] = energy
            continue
        path = scan_path.parent / attempt["file"]
        if not path.is_file():
            print(f"Missing CTMRG result: {path}")
            continue
        result = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        observables = result["observables"]
        if observables is not None and isfinite(observables["energy_per_spin"]):
            energies[attempt["chi"]] = observables["energy_per_spin"]
    return energies


def main() -> None:
    show_fig = True
    save_fig = False
    
    root = find_project_root(__file__)
    settings, campaign_dir = read_results(root)
    point = settings["point"]
    scan_id = point["scan_id"]
    point_dir = campaign_dir / "ctmrg" / scan_id
    attempt_name = point.get("ctmrg_attempt")
    scan_dir = point_dir / "attempts" / attempt_name if attempt_name else point_dir
    scan_path = scan_dir / "scan.json"
    if not (show_fig or save_fig):
        return
    if not scan_path.is_file():
        print(f"Missing scan summary: {scan_path}")
        return
    energies = read_energy_vs_chi(scan_path)
    if not energies:
        print(f"No converged CTMRG energies to plot in {scan_path}")
        return
    chi_values = sorted(energies)
    output_path = campaign_dir / "figures" / "chi" / scan_id if save_fig else None
    plot_energy_vs_chi(chi_values, [energies[chi] for chi in chi_values], show=show_fig, output_path=output_path)


if __name__ == "__main__":
    main()
