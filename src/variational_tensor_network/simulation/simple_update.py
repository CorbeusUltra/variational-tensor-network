import json
from collections.abc import Iterator
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

import torch

from variational_tensor_network._utils.reporting import (
    print_boxed,
    print_run_summary,
)
from variational_tensor_network.defaults import (
    DEFAULT_SU_INITIAL_METHOD,
    DEFAULT_SU_MAX_STEPS,
    DEFAULT_SU_SCHEDULE,
    DEFAULT_VERBOSITY,
)
from variational_tensor_network.initialize import (
    InitMethod,
    initial_simple_update_state,
    initial_state_from_lower_D_padding,
    initial_state_from_lower_D_svd,
)
from variational_tensor_network.models import MODELS, model_bond_hamiltonians
from variational_tensor_network.objects import BondOperators, BondWeights, Config
from variational_tensor_network.peps import TensorSites
from variational_tensor_network.plots.simple_update import (
    plot_simple_update_diagnostics,
)
from variational_tensor_network.simple_update import simple_update
from variational_tensor_network.tilings import TILINGS, Site, UnitCellCoord

type SUInitialization = InitMethod | Literal["lower_D_padding", "lower_D_svd", "nearby_h"]



def load_simple_update_state(path: Path) -> dict:
    summary = json.loads(path.with_name("scan.json").read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        if digest != summary["state_sha256"]:
            raise ValueError(f"SU state and summary do not match: {path}")
        stream.seek(0)
        tensors = torch.load(stream, map_location="cpu", weights_only=True)
    return {**tensors, **summary}


def matching_states(directory: Path, query: dict, *, include_sweeps: bool = False) -> Iterator[tuple[Path, dict]]:
    """Yield saved states matching every requested metadata field."""
    for scan_path in sorted(directory.glob("*/scan.json")):
        summary = json.loads(scan_path.read_text(encoding="utf-8"))
        metadata = summary["metadata"]
        if not include_sweeps and metadata.get("sweep_direction") is not None:
            continue
        if all(key in metadata and metadata[key] == value for key, value in query.items()):
            path = scan_path.with_name("state.pt")
            yield path, load_simple_update_state(path)


def is_usable_su_state(state: dict[str, Any]) -> bool:
    info = state["info_su"]
    return (info["status"] == "converged" and isfinite(info["energy_per_peps_site"]))


def find_lower_D_source(directory: Path, query: dict[str, Any], D: int, *, min_source_D: int = 2, include_sweeps: bool = False) -> tuple[Path, dict] | None:
    for lower_D in range(D - 1, min_source_D - 1, -1):
        states = matching_states(directory, {**query, "D": lower_D}, include_sweeps=include_sweeps)
        candidates = ((path, state) for path, state in states if is_usable_su_state(state))
        source = min(candidates, key=lambda item: item[1]["info_su"]["energy_per_peps_site"], default=None)
        if source is not None:
            return source
    return None


def load_nearby_h_source(source_path: Path, query: dict[str, Any], config: Config) -> tuple[Path, dict]:
    state = load_simple_update_state(source_path)
    metadata = state["metadata"]
    source_params = metadata["parameters"]
    target_params = query["parameters"]
    source_couplings = {k: v for k, v in source_params.items() if k != "h"}
    target_couplings = {k: v for k, v in target_params.items() if k != "h"}
    if (metadata["model"] != query["model"] or metadata["tiling"] != query["tiling"] or metadata["D"] != config.D or metadata["d"] != config.d or "h" not in source_params or "h" not in target_params or source_couplings != target_couplings or not is_usable_su_state(state)):
        raise ValueError(f"Incompatible or unconverged SU checkpoint: {source_path}")
    return source_path, state



def initialize_simple_update(config: Config, sites_coords: tuple[Site, ...], unitcell_coord: UnitCellCoord, H: BondOperators, query: dict[str, Any], seed: int, *, checkpoint_dir: Path, min_source_D: int, method: SUInitialization | None, tau_svd: float, verbosity: int = DEFAULT_VERBOSITY, source_path: Path | None = None) -> tuple[TensorSites, BondWeights, dict[str, Any]]:
    match method:
        case "random" | "ones":
            source = None
        case "nearby_h":
            if source_path is None:
                raise ValueError("nearby_h requires the previous SU checkpoint.")
            source = load_nearby_h_source(source_path, query, config)
        case None | "lower_D_padding" | "lower_D_svd":
            source = find_lower_D_source(checkpoint_dir, query, config.D, min_source_D=min_source_D, include_sweeps=(method is not None))
        case _:
            raise ValueError(f"Unknown simple-update initialization: {method!r}")
    if source is None:
        if method is None:
            method = DEFAULT_SU_INITIAL_METHOD
            if config.D > 2 and verbosity >= 1:
                print(f"No converged lower-D state found for D={config.D}. Using {method} initialization.")
        if method != "random" and method != "ones":
            raise ValueError(f"No compatible checkpoint for {method!r} at D={config.D}.")
        torch.manual_seed(seed)
        a_sites, bond_weights = initial_simple_update_state(config, sites_coords, method=method)
        return a_sites, bond_weights, {"initialization": method, "source_D": None, "source_filename": None}
    source_path, previous = source
    source_filename = f"{previous['metadata']['state_tag']}.pt"
    if method == "nearby_h":
        return previous["a_sites"], previous["bond_weights"], {"initialization": "nearby_h", "source_D": previous["metadata"]["D"], "source_filename": source_filename, "source_h": previous["metadata"]["parameters"]["h"]}
    source_D = previous["metadata"]["D"]
    if verbosity >= 1:
        print(f"Initializing D={config.D} from D={source_D}: {source_path}")
    a_sites = previous["a_sites"]
    bond_weights = previous["bond_weights"]
    if method is None:
        has_self_bonds = any(unitcell_coord(x + 1, y) == (x, y) or unitcell_coord(x, y + 1) == (x, y) for x, y in sites_coords)
        method = "lower_D_padding" if has_self_bonds else "lower_D_svd"
    if method == "lower_D_svd":
        a_sites, bond_weights = initial_state_from_lower_D_svd(a_sites, bond_weights, config.D, unitcell_coord, H, tau=tau_svd)
    else:
        a_sites, bond_weights = initial_state_from_lower_D_padding(a_sites, bond_weights, config.D)
    return a_sites, bond_weights, {"initialization": method, "source_D": source_D, "source_filename": source_filename}


def compute_simple_update(model_name: str, parameters_by_model: dict[str, dict[str, float]], tiling_name: str, D: int, seed: int, schedule: tuple[tuple[float, float], ...], *, checkpoint_dir: Path, min_source_D: int = 2, initialization: SUInitialization | None = None, max_sweeps: int, source_path: Path | None = None, verbosity: int) -> dict[str, Any]:
    model = MODELS[model_name]
    parameters = parameters_by_model[model_name]
    parameters = {name: float(value) for name, value in parameters.items()}
    parameters_text = ", ".join(f"{name}={value:g}" for name, value in parameters.items())
    d = model["d"]
    config = Config(d=d, D=D)
    sites_coords, unitcell_coord = TILINGS[tiling_name]
    H = model_bond_hamiltonians(model_name, parameters, sites_coords)
    heading = f"{model['label']} ({parameters_text}) | {tiling_name} | (D={D}, d={d})"
    if verbosity >= 1:
        print_boxed(heading)
    query = {"model": model_name, "parameters": parameters, "tiling": tiling_name}
    if not schedule:
        raise ValueError("schedule must contain at least one tau stage.")
    a_sites, bond_weights, init_metadata = initialize_simple_update(config, sites_coords, unitcell_coord, H, query, seed, method=initialization, checkpoint_dir=checkpoint_dir, min_source_D=min_source_D, tau_svd=schedule[0][0], verbosity=verbosity, source_path=source_path)
    if verbosity >= 1:
        suffix = " (auto)" if initialization is None else ""
        print(f"Initialization: {init_metadata['initialization']}{suffix}", flush=True)
    a_sites, bond_weights, info_su = simple_update(a_sites, bond_weights, unitcell_coord, H, schedule=schedule, max_sweeps=max_sweeps, verbosity=verbosity)
    print_run_summary("Simple update", info_su, verbosity=verbosity)
    if verbosity >= 1:
        spins_per_peps_site = MODELS[model_name]["spins_per_peps_site"]
        energy_per_spin = info_su["energy_per_peps_site"] / spins_per_peps_site
        print(f"  Energy per spin: {energy_per_spin:.12f}\n", flush=True)
    metadata = {
        "schema": 2,
        "model": model_name,
        "parameters": parameters,
        "tiling": tiling_name,
        "D": config.D,
        "d": config.d,
        "dtype": str(next(iter(a_sites.values())).dtype),
        **init_metadata,
        "seed": seed,
        "schedule": schedule,
        "max_sweeps": max_sweeps,
    }
    state = {"metadata": metadata, "a_sites": a_sites, "bond_weights": bond_weights, "info_su": info_su}
    return state



def write_json(path: Path, data: dict) -> None:
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def save_simple_update_state(state: dict[str, Any], output_dir: Path) -> Path:
    metadata = state["metadata"]
    identity_fields = ("schema", "model", "parameters", "tiling", "D", "d", "seed", "schedule", "max_sweeps", "initialization", "dtype", "source_filename")
    identity = {key: metadata[key] for key in identity_fields if key in metadata}
    direction = metadata.get("sweep_direction")
    if direction is not None:
        identity["sweep_direction"] = direction
    key = json.dumps(identity, sort_keys=True).encode("utf-8")
    tag = sha256(key).hexdigest()
    metadata["state_tag"] = tag
    checkpoint_dir = output_dir / tag
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint_dir / "state.pt"
    tensors = {key: state[key] for key in ("a_sites", "bond_weights")}
    with NamedTemporaryFile("w+b", dir=checkpoint_dir, delete=False) as stream:
        torch.save(tensors, stream)
        stream.flush()
        stream.seek(0)
        digest = file_digest(stream, "sha256").hexdigest()
    Path(stream.name).replace(state_path)
    info = state["info_su"].copy()
    history = {key: info.pop(key) for key in ("energy_history", "tau_error_history")}
    info["bond_energies"] = [{"site": list(site), "direction": direction, "energy": energy} for (site, direction), energy in info["bond_energies"].items()]
    write_json(checkpoint_dir / "convergence.json", {"state_sha256": digest, **history})
    write_json(checkpoint_dir / "scan.json", {"metadata": metadata, "info_su": info, "state_sha256": digest})
    return state_path


def run_simple_update(model_name: str, parameters_by_model: dict[str, dict[str, float]], tiling_name: str, D: int, seed: int, schedule: tuple[tuple[float, float], ...] = DEFAULT_SU_SCHEDULE, *, output_dir: Path, source_dir: Path | None = None, min_source_D: int = 2, max_sweeps: int = DEFAULT_SU_MAX_STEPS, initialization: SUInitialization | None = None, source_path: Path | None = None, verbosity: int = DEFAULT_VERBOSITY, sweep_direction: Literal["up", "down"] | None = None, show_fig: bool = False, save_fig: bool = False) -> tuple[Path, dict]:
    checkpoint_dir = output_dir / "simple_update"
    state = compute_simple_update(model_name, parameters_by_model, tiling_name, D, seed, schedule, checkpoint_dir=source_dir if source_dir is not None else checkpoint_dir, min_source_D=min_source_D, initialization=initialization, max_sweeps=max_sweeps, source_path=source_path, verbosity=verbosity)
    state["metadata"]["sweep_direction"] = sweep_direction
    state_path = save_simple_update_state(state, checkpoint_dir)
    if verbosity >= 1:
        print(f"\nSimple update saved under '{state_path}'.\n", flush=True)
        # print(f"Hash : {state_path.name}", flush=True)
    if show_fig or save_fig:
        info_su = state["info_su"]
        metadata = state["metadata"]
        output_dir = output_dir / "figures" / "simple_update" if save_fig else None
        plot_simple_update_diagnostics(info_su, metadata, show=show_fig, output_dir=output_dir)
    return state_path, state


def select_or_run_su(model_name: str, parameters_by_model: dict[str, dict[str, float]], tiling_name: str, D: int, seed: int, *, output_dir: Path, verbosity: int = DEFAULT_VERBOSITY) -> tuple[Path, dict[str, Any]]:
    parameters = parameters_by_model[model_name]
    query = {"model": model_name, "parameters": parameters, "tiling": tiling_name, "D": D}
    candidates = ((path, state) for path, state in matching_states(output_dir / "simple_update", query) if is_usable_su_state(state))
    selected = min(candidates, key=lambda item: item[1]["info_su"]["energy_per_peps_site"], default=None)
    if selected is None:
        if verbosity >= 1:
            print("\nNo converged saved state found. Running Simple Update.", flush=True)
        return run_simple_update(model_name, parameters_by_model, tiling_name, D, seed, output_dir=output_dir, verbosity=verbosity, show_fig=False, save_fig=False)
    if verbosity >= 1:
        model = MODELS[model_name]
        parameters_text = ", ".join(f"{name}={value:g}" for name, value in parameters.items())
        print_boxed(f"{model['label']} ({parameters_text}) | {tiling_name} | (D={D}, d={model['d']})")
    return selected
