import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.ctmrg import ctmrg
from variational_tensor_network.defaults import (
    DEFAULT_CTMRG_BOUNDARY_METHOD,
    DEFAULT_CTMRG_ENV_METHOD,
)
from variational_tensor_network.initialize import (
    initial_boundary,
    initial_env_sites,
)
from variational_tensor_network.models import MODELS, model_bond_hamiltonians
from variational_tensor_network.objects import BondOperators, Config, EnvSites
from variational_tensor_network.peps import (
    TensorSites,
    absorb_sqrt_weights,
    double_layer,
    get_site_weights,
)
from variational_tensor_network.plots.ctmrg import plot_ctmrg_convergence
from variational_tensor_network.tilings import TILINGS, UnitCellCoord

from .simple_update import is_usable_su_state, select_or_run_su, write_json

root = find_project_root(__file__)


@dataclass
class PreparedCTMRG:
    D: int
    d: int
    H: BondOperators
    unitcell_coord: UnitCellCoord
    a_tilde_sites: TensorSites
    A_sites: TensorSites
    spins_per_peps_site: int


def finite_or_none(value: float) -> float | None:
    return value if isfinite(value) else None


def prepare_ctmrg(state: dict[str, Any]) -> PreparedCTMRG:
    metadata = state["metadata"]
    model = MODELS[metadata["model"]]
    sites_coords, unitcell_coord = TILINGS[metadata["tiling"]]
    H = model_bond_hamiltonians(metadata["model"], metadata["parameters"], sites_coords)
    a_tilde_sites: TensorSites = {}
    for site, a in state["a_sites"].items():
        weights = get_site_weights(site, state["bond_weights"], unitcell_coord)
        a_tilde_sites[site] = absorb_sqrt_weights(a, weights)
    A_sites = {site: double_layer(a_tilde) for site, a_tilde in a_tilde_sites.items()}
    return PreparedCTMRG(D=metadata["D"], d=metadata["d"], H=H, unitcell_coord=unitcell_coord, a_tilde_sites=a_tilde_sites, A_sites=A_sites, spins_per_peps_site=model["spins_per_peps_site"])


def compute_ctmrg_environment(prepared: PreparedCTMRG, chi: int, *, max_cycles: int, conv_tol: float, boundary_method: str = DEFAULT_CTMRG_BOUNDARY_METHOD, environment_method: str = DEFAULT_CTMRG_ENV_METHOD, verbosity: int = 1, label: str = "CTMRG") -> tuple[EnvSites, dict[str, Any]]:
    config = Config(D=prepared.D, d=prepared.d, chi=chi)
    boundary = initial_boundary(config, method=boundary_method)
    initial_env = initial_env_sites(prepared.A_sites, boundary, config, method=environment_method)
    env_sites, info_ctmrg = ctmrg(initial_env, prepared.a_tilde_sites, prepared.unitcell_coord, config, prepared.H, max_cycles=max_cycles, conv_tol=conv_tol, verbosity=verbosity, label=label)
    info_ctmrg["boundary_initialization"] = boundary_method
    info_ctmrg["environment_initialization"] = environment_method
    return env_sites, info_ctmrg


def run_ctmrg(model_name: str, parameters_by_model: dict[str, dict[str, float]], tiling_name: str, D: int, seed: int, *, output_dir: Path, chi: int, max_cycles: int, conv_tol: float, verbosity: int = 1, show_fig: bool = False, save_fig: bool = False, by_site: bool = False) -> tuple[Path, dict[str, Any]]:
    """Run and save a fixed-chi CTMRG diagnostic."""
    state_path, state = select_or_run_su(model_name, parameters_by_model, tiling_name, D, seed, output_dir=output_dir, verbosity=verbosity)
    if not is_usable_su_state(state):
        raise RuntimeError(f"Unusable Simple Update state: {state_path}")
    print(f"PEPS state: {state_path}", flush=True)
    _, info = compute_ctmrg_environment(prepare_ctmrg(state), chi, max_cycles=max_cycles, conv_tol=conv_tol, verbosity=verbosity)
    result = {"metadata": {"su_metadata": state["metadata"]}, "info_ctmrg": info}
    results_dir = ctmrg_scan_dir(result["metadata"], output_dir=output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = save_ctmrg_convergence(result, results_dir)
    print(f"CTMRG result saved to {result_path}", flush=True)
    if show_fig or save_fig:
        figures_dir = output_dir / "figures" / "ctmrg" / results_dir.name
        output_path = figures_dir / f"cycles_{result_path.stem}" if save_fig else None
        plot_ctmrg_convergence(ctmrg_convergence_data(result), by_site=by_site, show=show_fig, output_path=output_path)
    return result_path, result


def ctmrg_scan_dir(metadata: dict[str, Any], *, output_dir: Path) -> Path:
    su_metadata = metadata["su_metadata"]
    state_tag = su_metadata.get("state_tag")
    if state_tag is not None:
        if not isinstance(state_tag, str) or len(state_tag) != 64 or any(char not in "0123456789abcdef" for char in state_tag):
            raise ValueError("Invalid Simple Update state tag.")
        return output_dir / "ctmrg" / state_tag
    scan_identity = {key: su_metadata[key] for key in ("schema", "model", "parameters", "tiling", "D", "d") }
    direction = su_metadata.get("sweep_direction")
    if direction is not None:
        scan_identity["sweep_direction"] = direction
    key = json.dumps(scan_identity, sort_keys=True, allow_nan=False).encode("utf-8")
    tag = sha256(key).hexdigest()
    return output_dir / "ctmrg" / tag


def ctmrg_convergence_data(result: dict[str, Any]) -> dict[str, Any]:
    info = result["info_ctmrg"]
    summary = {key: info[key] for key in ("D", "chi", "tolerance", "max_cycles", "stop_on_convergence", "required_stable_cycles", "status", "duration", "total_cycles", "stable_cycles")}
    summary["final_error"] = finite_or_none(info["final_error"])
    summary["error_history"] = [[finite_or_none(value) for value in errors.tolist()] for errors in info["error_history"]]
    summary["energy_history"] = [finite_or_none(value) for value in info["energy_history"]]
    summary["sites"] = [list(site) for site, direction in info["bond_rdms"] if direction == "r"]
    summary["stable_cycles_history"] = info["stable_cycles_history"]
    return {"metadata": result["metadata"], "info_ctmrg": summary, "measurement_error": result.get("measurement_error")}


def save_ctmrg_convergence(result: dict[str, Any], scan_dir: Path) -> Path:
    scan_dir.mkdir(parents=True, exist_ok=True)
    chi = result["info_ctmrg"]["chi"]
    path = scan_dir / f"convergence_chi={chi}.json"
    write_json(path, ctmrg_convergence_data(result))
    return path


def save_scan_summary(scan_dir: Path, summary: dict[str, Any]) -> Path:
    scan_dir.mkdir(parents=True, exist_ok=True)
    output_path = scan_dir / "scan.json"
    with NamedTemporaryFile("w", dir=scan_dir, suffix=".tmp", encoding="utf-8", delete=False) as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output_path)
    return output_path


def save_ctmrg_tensors(path: Path, tensors: dict) -> None:
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        torch.save(tensors, stream)
    Path(stream.name).replace(path)
