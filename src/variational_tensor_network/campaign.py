import json
import re
import tomllib
from datetime import datetime
from itertools import groupby
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from . import defaults
from .models import MODELS
from .tilings import TILINGS

COUPLINGS = {
    "heisenberg": {"J"},
    "ffb": {"JD", "J"},
    "shastry_sutherland": {"JD", "J"},
    "x_shastry_sutherland": {"JD", "J1", "J2"},
    "bilayer": {"JD", "J1", "J2"},
}

SU_DEFAULTS = {
    "seed": defaults.DEFAULT_SEED,
    "max_sweeps": defaults.DEFAULT_SU_MAX_STEPS,
    "schedule": [list(stage) for stage in defaults.DEFAULT_SU_SCHEDULE],
}

CTMRG_DEFAULTS = {
    "max_chi_iterations": defaults.DEFAULT_CHI_MAX_STEPS,
    "conv_tol_chi": defaults.DEFAULT_CHI_TOL,
    "max_ctmrg_cycles": defaults.DEFAULT_CTMRG_MAX_STEPS,
    "conv_tol_ctmrg": defaults.DEFAULT_CTMRG_TOL,
    "required_stable_chi_iteration": defaults.DEFAULT_CHI_STABLE_STEPS,
}

SECTIONS = {
    "campaign": {"name"},
    "model": {"name", "tiling", "couplings"},
    "grid": {"D", "h"},
    "scan": {"mode"},
    "initialization": {"method", "min_source_D", "source_campaign"},
    "su": set(SU_DEFAULTS),
    "ctmrg": set(CTMRG_DEFAULTS),
}


def read_toml(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def campaign_name(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid campaign name: {value!r}")
    return value


def finite_number(value: object, key: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{key} must be a finite number.")
    return float(value)


def integer(value: object, key: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}.")
    return value


def field_values(spec: list | dict) -> list[float]:
    if isinstance(spec, list):
        fields = [finite_number(value, "grid.h") for value in spec]
    elif isinstance(spec, dict) and set(spec) == {"start", "stop", "step"}:
        start, stop, step = (finite_number(spec[key], f"grid.h.{key}") for key in ("start", "stop", "step"))
        values = np.arange(start, stop, step).round(10)
        fields = values[values < stop].tolist()
    else:
        raise ValueError("grid.h must be a list or a dictionnary with start, stop and step.")
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("grid.h must contain distinct values.")
    return sorted(fields)


def load_config(path: Path) -> dict:
    config = read_toml(path)
    if set(config) - SECTIONS.keys():
        raise ValueError(f"Unknown sections: {sorted(set(config) - SECTIONS.keys())}")
    for section, allowed in SECTIONS.items():
        table = config.setdefault(section, {})
        if not isinstance(table, dict) or set(table) - allowed:
            raise ValueError(f"Invalid keys in [{section}]. Expected keys: {sorted(allowed)}")
    campaign_name(config["campaign"].get("name"))
    model = config["model"]
    name, tiling = model.get("name"), model.get("tiling")
    if name not in MODELS or tiling not in TILINGS:
        raise ValueError(f"Unknown model or tiling: {name!r}, {tiling!r}")
    couplings = model.get("couplings", {})
    if not isinstance(couplings, dict) or set(couplings) != COUPLINGS[name]:
        raise ValueError(f"{name} expects exactly these couplings: {sorted(COUPLINGS[name])}")
    model["couplings"] = {key: finite_number(value, key) for key, value in couplings.items()}
    dimensions = config["grid"].get("D")
    if not isinstance(dimensions, list) or not dimensions:
        raise ValueError("grid.D must be a non-empty list.")
    dimensions = [integer(value, "grid.D") for value in dimensions]
    if len(set(dimensions)) != len(dimensions):
        raise ValueError("grid.D must contain distinct dimensions.")
    config["grid"] = {"D": sorted(dimensions), "h": field_values(config["grid"].get("h"))}
    mode = config["scan"].setdefault("mode", "independent")
    if mode not in ("independent", "continuation"):
        raise ValueError(f"Unknown scan mode: {mode!r}")
    init = config["initialization"]
    method = init.setdefault("method", "auto")
    if method not in ("auto", "random", "ones", "lower_D_svd", "lower_D_padding"):
        raise ValueError(f"Unknown initialization method: {method!r}")
    integer(init.setdefault("min_source_D", 2), "initialization.min_source_D")
    if "source_campaign" in init:
        campaign_name(init["source_campaign"])
    if method == "lower_D_svd":
        sites, unitcell_coord = TILINGS[tiling]
        if any(unitcell_coord(x + 1, y) == (x, y) or unitcell_coord(x, y + 1) == (x, y) for x, y in sites):
            raise ValueError("Explicit lower_D_svd requires a tiling without self-bonds.")
    su = config["su"] = {**SU_DEFAULTS, **config["su"]}
    integer(su["seed"], "su.seed", minimum=0)
    integer(su["max_sweeps"], "su.max_sweeps")
    schedule = su["schedule"]
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("su.schedule must be a non-empty list of [tau, tolerance] stages.")
    for stage in schedule:
        if not isinstance(stage, list) or len(stage) != 2:
            raise ValueError("Each SU stage must contain tau and tolerance.")
        if any(finite_number(value, "su.schedule") <= 0 for value in stage):
            raise ValueError("SU tau and tolerance must be positive.")
    ctmrg = config["ctmrg"] = {**CTMRG_DEFAULTS, **config["ctmrg"]}
    for key, value in ctmrg.items():
        if key.startswith("conv_tol"):
            if finite_number(value, key) <= 0:
                raise ValueError(f"{key} must be positive.")
        else:
            integer(value, key)
    if ctmrg["required_stable_chi_iteration"] >= ctmrg["max_chi_iterations"]:
        raise ValueError("The chi scan needs more iterations than stable differences.")
    return config


def make_points(config: dict) -> list[dict]:
    fields = config["grid"]["h"]
    branches = [(None, fields)]
    if config["scan"]["mode"] == "continuation":
        branches = [("up", fields), ("down", fields[::-1])]
    return [{"D": D, "h": h, "sweep_direction": direction} for D in config["grid"]["D"] for direction, ordered_fields in branches for h in ordered_fields]


def work_units(points: list[dict]) -> list[list[dict]]:
    if points[0]["sweep_direction"] is None:
        return [[point] for point in points]
    return [list(branch) for _, branch in groupby(points, key=lambda point: (point["D"], point["sweep_direction"]))]


def render_toml(config: dict) -> str:
    tables = []
    def add_table(name: str, table: dict) -> None:
        entries = [f"{key} = {json.dumps(value, ensure_ascii=True, allow_nan=False)}" for key, value in table.items() if not isinstance(value, dict)]
        tables.append("\n".join([f"[{name}]", *entries]))
        for key, value in table.items():
            if isinstance(value, dict):
                add_table(f"{name}.{key}", value)
    for name, table in config.items():
        add_table(name, table)
    return "\n\n".join(tables) + "\n"


def read_campaign(directory: Path) -> tuple[dict, list[dict]]:
    config = read_toml(directory / "config_used.toml")
    points = json.loads((directory / "points.json").read_text(encoding="utf-8"))
    return config, points


def prepare_campaign(root: Path) -> Path:
    config = load_config(root / "config.toml")
    directory = root / "data" / "campaigns" / config["campaign"]["name"]
    for folder in ("simple_update", "ctmrg", "figures", "logs"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    staging_dir = Path(mkdtemp(prefix=f".{timestamp}-", dir=directory / "logs"))
    (staging_dir / "config_used.toml").write_text(render_toml(config), encoding="utf-8")
    points = make_points(config)
    (staging_dir / "points.json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")
    launch_dir = staging_dir.with_name(staging_dir.name.removeprefix("."))
    return staging_dir.rename(launch_dir)


def read_results(root: Path) -> tuple[dict, Path]:
    settings = read_toml(root / "results.toml")
    name = campaign_name(settings.get("campaign"))
    if settings.get("transfer") not in ("summary", "full"):
        raise ValueError("results.toml: transfer must be 'summary' or 'full'.")
    return settings, root / "data" / "campaigns" / name


# Legacy

# def prepare_campaign(root: Path) -> Path:
#     config = load_config(root / "config.toml")
#     points = make_points(config)
#     parent = root / "data" / "campaigns"
#     name = config["campaign"]["name"]
#     directory = parent / name
#     parent.mkdir(parents=True, exist_ok=True)
#     with (parent / f".{name}.prepare.lock").open("a") as lock:
#         fcntl.flock(lock, fcntl.LOCK_EX)
#         if directory.exists():
#             try:
#                 saved_config, saved_points = read_campaign(directory)
#             except FileNotFoundError as error:
#                 raise ValueError(f"{directory} has no frozen campaign files. Choose a new name.") from error
#             if saved_config != config or saved_points != points:
#                 changed = [section for section in config if config[section] != saved_config.get(section)]
#                 if saved_points != points:
#                     changed.append("points.json")
#                 raise ValueError(f"Campaign {name!r} conflicts in {', '.join(changed)}. Choose a new name.")
#             return directory
#         staging = Path(mkdtemp(prefix=f".{name}.", dir=parent))
#         (staging / "config_used.toml").write_text(render_toml(config), encoding="utf-8")
#         (staging / "points.json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")
#         for folder in ("simple_update", "ctmrg", "figures", "logs"):
#             (staging / folder).mkdir()
#         staging.rename(directory)
#     return directory