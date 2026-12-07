"""Plot CTMRG diagnostics from a saved scan."""

import json

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import read_results
from variational_tensor_network.plots.ctmrg import plot_ctmrg_convergence


def main() -> None:
    show_fig = True
    save_fig = False
    by_site = True

    root = find_project_root(__file__)
    settings, campaign_dir = read_results(root)
    scan_id = settings["point"]["scan_id"]
    point_dir = campaign_dir / "ctmrg" / scan_id
    attempt_name = settings["point"].get("ctmrg_attempt")
    scan_dir = point_dir / "attempts" / attempt_name if attempt_name else point_dir
    scan_path = scan_dir / "scan.json"
    if not scan_path.is_file():
        raise SystemExit(f"Missing CTMRG summary: {scan_path}")
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    attempts = scan["attempts"]
    if not attempts:
        raise SystemExit(f"No completed CTMRG history in {scan_path}")
    chi = scan["selected_chi"]
    attempt = attempts[-1] if chi is None else next(a for a in attempts if a["chi"] == chi)
    result_path = scan_dir / attempt["convergence_file"]
    if not (show_fig or save_fig):
        return
    if not result_path.is_file():
        print(f"Missing CTMRG result: {result_path}")
        return
    result = json.loads(result_path.read_text(encoding="utf-8"))
    output_dir = campaign_dir / "figures" / "ctmrg" / result_path.parent.name
    plot_ctmrg_convergence(result, by_site=by_site, show=show_fig, output_path=output_dir / f"cycles_{result_path.stem}" if save_fig else None)


if __name__ == "__main__":
    main()
