"""Provide functions to optimize peps state, and measure them."""

from dataclasses import fields
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import torch

from variational_tensor_network._utils.reporting import (
    print_observables,
    print_run_summary,
)
from variational_tensor_network.correlation_length import inverse_correlation_lengths
from variational_tensor_network.defaults import (
    DEFAULT_CHI_MAX_STEPS,
    DEFAULT_CHI_OFFSET,
    DEFAULT_CHI_STABLE_STEPS,
    DEFAULT_CHI_STEP_FACTOR,
    DEFAULT_CHI_TOL,
    DEFAULT_CTMRG_MAX_STEPS,
    DEFAULT_CTMRG_TOL,
    DEFAULT_VERBOSITY,
)
from variational_tensor_network.models import MODELS
from variational_tensor_network.objects import EnvSites
from variational_tensor_network.plots.ctmrg import plot_energy_vs_chi

from .ctmrg import (
    PreparedCTMRG,
    compute_ctmrg_environment,
    ctmrg_scan_dir,
    prepare_ctmrg,
    save_ctmrg_convergence,
    save_ctmrg_tensors,
    save_scan_summary,
)
from .measurement import (
    measure_dimer_observables,
    measure_magnetization_x,
    measure_magnetization_z,
    measure_spin_spin_correlations,
    validate_observables,
)
from .simple_update import (
    is_usable_su_state,
    load_simple_update_state,
    select_or_run_su,
)


def compute_chi_result(prepared: PreparedCTMRG, chi: int, *, su_provenance: dict[str, Any], max_cycles: int, conv_tol: float, verbosity: int, label: str) -> tuple[dict[str, Any], EnvSites]:
    env_sites, info_ctmrg = compute_ctmrg_environment(prepared, chi, max_cycles=max_cycles, conv_tol=conv_tol, verbosity=verbosity, label=label)
    print_run_summary("CTMRG", info_ctmrg, verbosity)
    spins_per_peps_site = prepared.spins_per_peps_site
    energy_per_spin = info_ctmrg["energy_per_peps_site"] / spins_per_peps_site
    observables = None
    measurement_error = None
    if info_ctmrg["status"] == "converged":
        local_x, m_x_over_m_sat = measure_magnetization_x(info_ctmrg["bond_rdms"], spins_per_peps_site)
        local_z, m_z_over_m_sat = measure_magnetization_z(info_ctmrg["bond_rdms"], spins_per_peps_site)
        correlations = measure_spin_spin_correlations(info_ctmrg["bond_rdms"], spins_per_peps_site)
        observables = {"energy_per_spin": energy_per_spin, "m_x_over_m_sat": m_x_over_m_sat, "local_magnetization_x": local_x, "m_z_over_m_sat": m_z_over_m_sat, "local_magnetization_z": local_z, "spin_spin_correlations": correlations}
        if spins_per_peps_site == 2:
            observables["dimer_observables"] = measure_dimer_observables(info_ctmrg["bond_rdms"])
        try:
            validate_observables(observables)
        except FloatingPointError as error:
            measurement_error = str(error)
            observables = None
    metadata = {
        "schema": 1,
        "su_sha256": su_provenance["sha256"],
        "su_metadata": su_provenance["su_metadata"],
        "chi": chi,
        "tolerance": info_ctmrg["tolerance"],
        "max_cycles": info_ctmrg["max_cycles"],
        "required_stable_cycles": info_ctmrg["required_stable_cycles"],
        "stop_on_convergence": info_ctmrg["stop_on_convergence"],
        "boundary_initialization": info_ctmrg["boundary_initialization"],
        "environment_initialization": info_ctmrg["environment_initialization"],
    }
    # environment = {site: {field.name: getattr(env, field.name) for field in fields(env)} for site, env in env_sites.items()}
    return {"metadata": metadata, "info_ctmrg": info_ctmrg, "observables": observables, "measurement_error": measurement_error}, env_sites  # , "environment": environment


def finish_chi_scan(summary: dict[str, Any], *, point_dir: Path, scan_dir: Path, selected_result: dict[str, Any] | None, stable_steps: int, verbosity: int) -> None:
    status = summary["status"]
    attempts = summary["attempts"]
    last_chi = attempts[-1]["chi"]
    required_stable_steps = summary["criterion"]["required_stable_chi_iteration"]
    converged = (status == "converged")
    if converged:
        obs = selected_result["observables"]
        summary.update(selected_chi=last_chi, m_z_over_m_sat=obs["m_z_over_m_sat"], energy_per_spin=obs["energy_per_spin"])
        local_x = obs["local_magnetization_x"]
        local_z = obs["local_magnetization_z"]
        summary["m_x_over_m_sat"] = obs["m_x_over_m_sat"]
        summary["local_magnetization"] = [ {"site": list(site), "S_x": list(local_x[site]), "S_z": list(local_z[site])} for site in sorted(local_x) ]
        summary["spin_spin_correlations"] = [ { "site": list(site), "direction": direction, "pairs": [{"spins": [i, j], "value": value} for (i, j), value in pairs.items() ]} for (site, direction), pairs in sorted(obs["spin_spin_correlations"].items())]
        if "dimer_observables" in obs:
            summary["dimer_observables"] = [{"site": list(site), **values} for site, values in sorted(obs["dimer_observables"].items())]
    if selected_result is not None and "correlation_length" in selected_result:
        summary["correlation_length"] = selected_result["correlation_length"]
    summary_path = save_scan_summary(scan_dir, summary)
    if converged:
        relative_dir = scan_dir.relative_to(point_dir)
        published = {
            **summary,
            "published_attempt": relative_dir.as_posix(),
            "attempts": [{ **attempt, "convergence_file": (relative_dir / attempt["convergence_file"]).as_posix()} for attempt in attempts],
            "artifacts": {name: (relative_dir / filename).as_posix() for name, filename in summary["artifacts"].items()},
        }
        save_scan_summary(point_dir, published)
    if verbosity >= 1:
        print(f"Chi scan: {status} | last chi={last_chi} | "
              f"{len(attempts)} attempts | "
              f"stable energy differences={stable_steps}/{required_stable_steps} | "
              f"{summary_path}",
              flush=True)
        print(f"Folder hash : {point_dir.name}")


def chi_scan(prepared: PreparedCTMRG, *, output_dir: Path, max_chi_iterations: int = DEFAULT_CHI_MAX_STEPS, conv_tol_chi: float = DEFAULT_CHI_TOL, max_ctmrg_cycles: int = DEFAULT_CTMRG_MAX_STEPS, conv_tol_ctmrg: float, required_stable_chi_iteration: int, verbosity: int = 1, su_provenance: dict[str, Any]) -> dict[str, Any]:
    if max_chi_iterations < 1:
        raise ValueError("max_chi_iterations must be at least 1.")
    D = prepared.D
    previous_energy_per_spin = None
    stable_steps = 0
    su_metadata = su_provenance["su_metadata"]
    attempts: list[dict[str, Any]] = []
    summary = {
        "point": {key: su_metadata[key] for key in ("model", "D", "tiling", "parameters")},
        "su_sha256": su_provenance["sha256"],
        "criterion": {"observable": "energy_per_spin", "tolerance": conv_tol_chi, "required_stable_chi_iteration": required_stable_chi_iteration, "max_chi_iterations": max_chi_iterations},
        "ctmrg_settings": {"tolerance": conv_tol_ctmrg, "max_cycles": max_ctmrg_cycles},
        "status": "running",
        "attempts": attempts,
        "selected_chi": None,
        "m_z_over_m_sat": None,
        "energy_per_spin": None,
        "sweep_direction": su_metadata.get("sweep_direction")
    }
    point_dir = ctmrg_scan_dir({"su_metadata": su_metadata}, output_dir=output_dir)
    attempts_dir = point_dir / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    scan_dir = Path(mkdtemp(prefix="run-", dir=attempts_dir))
    save_scan_summary(scan_dir, summary)
    selected_result = None
    history_ctmrg = {}
    last_observables = None
    for index in range(1, max_chi_iterations + 1):
        chi = D**2 + DEFAULT_CHI_OFFSET + DEFAULT_CHI_STEP_FACTOR * D * (index - 1)
        result, env_sites = compute_chi_result(prepared, chi, su_provenance=su_provenance, max_cycles=max_ctmrg_cycles, conv_tol=conv_tol_ctmrg, verbosity=verbosity, label=f"CTMRG {index}/{max_chi_iterations}")
        info_ctmrg = result["info_ctmrg"]
        history_ctmrg[chi] = info_ctmrg
        observables = result["observables"]
        delta_energy = None
        if observables is not None and previous_energy_per_spin is not None:
            delta_energy = abs(observables["energy_per_spin"] - previous_energy_per_spin)
            stable_steps = stable_steps + 1 if delta_energy <= conv_tol_chi else 0
        selected = delta_energy is not None and stable_steps >= required_stable_chi_iteration
        if selected:
            try:
                inverse_lengths = inverse_correlation_lengths(env_sites, prepared.unitcell_coord)
            except (FloatingPointError, torch.linalg.LinAlgError) as error:
                print(f"Correlation length failed at D={D}, chi={chi}: {error}", flush=True)
            else:
                result["correlation_length"] = {"width": 0, "inverse": inverse_lengths}
        path = save_ctmrg_convergence(result, scan_dir)
        attempts.append({"chi": chi, "convergence_file": path.name, "ctmrg_status": info_ctmrg["status"], "delta_energy_per_spin": delta_energy, "measurement_error": result["measurement_error"], "energy_per_spin": observables["energy_per_spin"] if observables is not None else None})
        save_scan_summary(scan_dir, summary)
        if observables is None:
            summary["status"] = ("measurement_failed" if result["measurement_error"] is not None else "ctmrg_failed")
            break
        last_observables = observables
        if verbosity >= 1:
            print_observables(observables["local_magnetization_z"], observables["m_z_over_m_sat"], observables["energy_per_spin"])
        if selected:
            summary["status"] = "converged"
            saved_envs = {site: {field.name: getattr(env, field.name) for field in fields(env)} for site, env in env_sites.items()}
            save_ctmrg_tensors(scan_dir / "rdms.pt", info_ctmrg["bond_rdms"])
            save_ctmrg_tensors(scan_dir / "envs.pt", saved_envs)
            summary["artifacts"] = {"rdms": "rdms.pt", "envs": "envs.pt"}
            summary["bond_energies"] = [{"site": list(site), "direction": direction, "energy": energy} for (site, direction), energy in info_ctmrg["bond_energies"].items()]
            selected_result = result
            break
        previous_energy_per_spin = observables["energy_per_spin"]
    if summary["status"] == "running":
        summary["status"] = "not_converged"
    finish_chi_scan(summary, point_dir=point_dir, scan_dir=scan_dir, selected_result=selected_result, stable_steps=stable_steps, verbosity=verbosity)
    summary.update(history_ctmrg=history_ctmrg, scan_path=scan_dir / "scan.json")
    if selected_result is not None:
        summary["selected_observables"] = selected_result["observables"]
    elif last_observables is not None:
        summary.update(energy_per_spin=last_observables["energy_per_spin"], m_z_over_m_sat=last_observables["m_z_over_m_sat"])
    return summary


def run_chi_scan(model_name: str, parameters_by_model: dict[str, dict[str, float]], tiling_name: str, D: int, seed: int, *, output_dir: Path, max_chi_iterations: int = DEFAULT_CHI_MAX_STEPS, conv_tol_chi: float = DEFAULT_CHI_TOL, required_stable_chi_iteration: int = DEFAULT_CHI_STABLE_STEPS, max_ctmrg_cycles: int = DEFAULT_CTMRG_MAX_STEPS, conv_tol_ctmrg: float = DEFAULT_CTMRG_TOL, su_state_path: Path | None = None, verbosity: int = DEFAULT_VERBOSITY, show_fig: bool = False, save_fig: bool = False) -> dict:
    state_path = su_state_path
    if state_path is None:
        state_path, _ = select_or_run_su(model_name, parameters_by_model, tiling_name, D, seed, output_dir=output_dir, verbosity=verbosity)
    state = load_simple_update_state(state_path)
    su_sha256 = state["state_sha256"]
    su_metadata = state["metadata"]
    expected_point = {"model": model_name, "parameters": {name: float(value) for name, value in parameters_by_model[model_name].items()}, "tiling": tiling_name, "D": D}
    mismatches = [key for key, value in expected_point.items() if su_metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"Incompatible SU checkpoint {state_path}: mismatched {', '.join(mismatches)}.")
    su_provenance = {"sha256": su_sha256, "su_metadata": su_metadata}
    info_su = state["info_su"]
    if not is_usable_su_state(state):
        if verbosity >= 1:
            print(f"Chi scan: su_failed | SU state: {state_path}", flush=True)
        return {"status": "su_failed", "su_state_path": str(state_path), "info_su": info_su, "attempts": [], "scan_path": None, "m_z_over_m_sat": None}
    spins_per_peps_site = MODELS[model_name]["spins_per_peps_site"]
    energy_per_spin = state['info_su']['energy_per_peps_site'] / spins_per_peps_site
    if verbosity >= 1:
        print(f"\nSelected state: {state_path}")
        print(f"SU schedule: {su_metadata['schedule']}")
        print(f"SU energy per spin: {energy_per_spin:.12f}\n", flush=True)
    prepared = prepare_ctmrg(state)
    summary = chi_scan(prepared, output_dir=output_dir, max_chi_iterations=max_chi_iterations, conv_tol_chi=conv_tol_chi, max_ctmrg_cycles=max_ctmrg_cycles, conv_tol_ctmrg=conv_tol_ctmrg, required_stable_chi_iteration=required_stable_chi_iteration, verbosity=verbosity, su_provenance=su_provenance)
    if not (show_fig or save_fig):
        return summary
    history_ctmrg = summary["history_ctmrg"]
    chi_values = [chi for chi, result in history_ctmrg.items() if result["status"] == "converged" and isfinite(result["energy_per_peps_site"])]
    if not chi_values:
        return summary
    energies = [history_ctmrg[chi]["energy_per_peps_site"] / spins_per_peps_site for chi in chi_values]
    output_path = None
    if save_fig:
        parameters_tag = "_".join(f"{key}={value}" for key, value in su_metadata["parameters"].items())
        name = ( f"ctmrg_energy_vs_chi_{su_metadata['model']}_{su_metadata['tiling']}_D={su_metadata['D']}_{parameters_tag}_seed={su_metadata['seed']}")
        output_path = output_dir / "figures" / "ctmrg" / name
    plot_energy_vs_chi(chi_values, energies, show=show_fig, output_path=output_path)
    return summary
