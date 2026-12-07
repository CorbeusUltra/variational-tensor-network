from math import isfinite, log1p

import torch
from torch import Tensor

from .objects import EnvSites
from .tilings import UnitCellCoord, make_accessor


def _translation_period(env_sites: EnvSites, unitcell_coord: UnitCellCoord, dx: int, dy: int) -> int:
    for period in range(1, len(env_sites) + 1):
        if all(unitcell_coord(x + period * dx, y + period * dy) == (x, y) for x, y in env_sites):
            return period
    raise ValueError("No translation period found for the unit cell.")


def _transfer_step(first: Tensor, second: Tensor) -> Tensor:
    input_size = first.shape[0] * second.shape[2]
    output_size = first.shape[2] * second.shape[0]
    return torch.einsum("aip,qib->abpq", first, second).reshape(input_size, output_size)


def _inverse_correlation_length(edge_pairs: list[tuple[Tensor, Tensor]]) -> float | None:
    first_pair, *remaining_pairs = edge_pairs
    transfer = _transfer_step(*first_pair)
    for pair in remaining_pairs:
        transfer = transfer @ _transfer_step(*pair)
    if transfer.shape[0] != transfer.shape[1]:
        raise ValueError("The transfer operator must be square after one period.")
    if transfer.shape[0] == 1:
        return None
    lambda0, lambda1 = torch.linalg.eigvals(transfer).abs().topk(2).values.tolist()
    if not isfinite(lambda0) or not isfinite(lambda1) or lambda0 == 0:
        raise FloatingPointError("Invalid transfer spectrum.")
    if lambda1 == 0:
        return None
    log_ratio = log1p((lambda0 - lambda1) / lambda1)
    return log_ratio / len(edge_pairs)


def inverse_correlation_lengths(env_sites: EnvSites, unitcell_coord: UnitCellCoord) -> dict[str, float | None]:
    """Measure width-zero channels in inverse PEPS lattice spacings."""
    period_x = _translation_period(env_sites, unitcell_coord, 1, 0)
    period_y = _translation_period(env_sites, unitcell_coord, 0, 1)
    values: dict[str, float | None] = {}
    for cut in range(period_y):
        env_at = make_accessor(env_sites, (0, cut), unitcell_coord)
        pairs = [(env_at(step, 0).T_u, env_at(step, 1).T_d) for step in range(period_x)]
        values[f"x{cut}"] = _inverse_correlation_length(pairs)
    for cut in range(period_x):
        env_at = make_accessor(env_sites, (cut, 0), unitcell_coord)
        pairs = [(env_at(0, step).T_l.transpose(0, 2), env_at(1, step).T_r.transpose(0, 2)) for step in range(period_y)]
        values[f"y{cut}"] = _inverse_correlation_length(pairs)
    return values
