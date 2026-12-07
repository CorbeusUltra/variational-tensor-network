"""Follow a D=3 PEPS as the magnetic field increases."""

import json
from pathlib import Path

import numpy as np

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.defaults import DEFAULT_SU_MAX_STEPS
from variational_tensor_network.simulation.chi_scan import run_chi_scan
from variational_tensor_network.simulation.simple_update import compute_simple_update, is_usable_su_state, load_simple_update_state, save_simple_update_state


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def energies_by_chi(scan: dict) -> dict[int, float]:
    return {attempt["chi"]: attempt["energy_per_spin"] for attempt in scan.get("attempts", []) if attempt["ctmrg_status"] == "converged" and attempt["energy_per_spin"] is not None}


def main() -> None:
    root = find_project_root(__file__)
    reference_dir = root / "data" / "campaigns" / "frustrated-bilayer-final-test"
    source_path = reference_dir / "simple_update" / "66faee4ecd37e3e2557378f2f71483758e160ed167ba186a9a72176bc2d2ef8b" / "state.pt"
    output_dir = root / "data" / "scratch" / "nearby_h_bilayer_D2_up"
    source = load_simple_update_state(source_path)
    if not is_usable_su_state(source):
        raise ValueError(f"Initial SU checkpoint has not converged: {source_path}")
    metadata = source["metadata"]
    model, tiling, D, seed = (metadata[key] for key in ("model", "tiling", "D", "seed"))
    source_h = metadata["parameters"]["h"]
    couplings = {key: value for key, value in metadata["parameters"].items() if key != "h"}
    schedule = ((0.01, 1e-6), (0.005, 1e-7), (0.001, 1e-8))
    h_step = 0.1
    last_h = 1.7
    fields = np.arange(source_h + h_step, last_h + h_step / 2, h_step).round(4)
    references = {}
    for path in sorted((reference_dir / "ctmrg").glob("*/scan.json")):
        scan = read_json(path)
        if scan["status"] != "converged" or scan.get("sweep_direction") is not None:
            continue
        point = scan["point"]
        if (point["model"], point["tiling"], point["D"]) != (model, tiling, D):
            continue
        params = point["parameters"]
        if {key: value for key, value in params.items() if key != "h"} != couplings:
            continue
        h = params["h"]
        if h in references:
            raise ValueError(f"Multiple independent references at h={h:g}")
        references[h] = scan
    for h in fields.tolist():
        parameters = {model: {**couplings, "h": h}}
        point_dir = output_dir / f"h={h:.3f}"
        point_dir.mkdir(parents=True, exist_ok=False)
        state = compute_simple_update(model, parameters, tiling, D, seed, schedule, initialization="nearby_h", checkpoint_dir=point_dir, source_path=source_path, max_sweeps=DEFAULT_SU_MAX_STEPS, verbosity=2)
        state["metadata"]["sweep_direction"] = "up"
        state_path = save_simple_update_state(state, point_dir)
        scan = run_chi_scan(model, parameters, tiling, D, seed, output_dir=output_dir, su_state_path=state_path)
        scan_path = scan.get("scan_path")
        reference = references.get(h, {})
        converged = (scan["status"] == "converged")
        nearby = energies_by_chi(scan) if converged else {}
        random = energies_by_chi(reference)
        chi = max(nearby.keys() & random.keys(), default=None)
        delta = nearby[chi] - random[chi] if chi is not None else None
        summary = {
            "h": h,
            "source_h": state["metadata"]["source_h"],
            "source_checkpoint": str(source_path.relative_to(root)),
            "checkpoint": str(state_path.relative_to(root)),
            "su_status": state["info_su"]["status"],
            "chi_status": scan["status"],
            "chi_scan": str(scan_path.relative_to(root)) if scan_path is not None else None,
            "selected_chi": scan.get("selected_chi"),
            "energy_per_spin": scan.get("energy_per_spin") if converged else None,
            "m_z_over_m_sat": scan.get("m_z_over_m_sat") if converged else None,
            "random_scan_status": reference.get("status"),
            "comparison_chi": chi,
            "nearby_energy_per_spin": nearby.get(chi),
            "random_energy_per_spin": random.get(chi),
            "delta_energy_per_spin": delta,
        }
        summary_path = point_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"h={h:.3f} | chi scan: {scan['status']} | {summary_path}", flush=True)
        if not converged:
            break
        if chi is None:
            print("No converged energy at a common chi.", flush=True)
        else:
            print(f"chi={chi} | E_nearby - E_random = {delta:+.3e} per spin", flush=True)
            if delta > 0:
                print("Continuation energy is higher. Stopping at this field.", flush=True)
                break
        source_path = state_path


if __name__ == "__main__":
    main()
