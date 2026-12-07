"""Plot Simple Update diagnostics from a saved state."""

import json

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import read_results
from variational_tensor_network.plots.simple_update import plot_simple_update_diagnostics


def main() -> None:
    show_fig = True
    save_fig = False
    
    root = find_project_root(__file__)
    settings, campaign_dir = read_results(root)
    scan_id = settings["point"]["scan_id"]
    state_path = campaign_dir / "simple_update" / scan_id / "state.pt"
    output_dir = campaign_dir / "figures" / "simple_update" if save_fig else None
    summary = json.loads(state_path.with_name("scan.json").read_text())
    history = json.loads(state_path.with_name("convergence.json").read_text())
    if history["state_sha256"] != summary["state_sha256"]:
        raise ValueError("SU summary and convergence history do not match.")
    info_su = summary["info_su"] | {key: history[key] for key in ("energy_history", "tau_error_history")}
    plot_simple_update_diagnostics(info_su, summary["metadata"], show=show_fig, output_dir=output_dir)


if __name__ == "__main__":
    main()
