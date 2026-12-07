"""Initialize the bulk states and their environments."""

from math import isfinite
from typing import Literal, get_args

import torch
from torch import Tensor, ones, rand
from torch.linalg import vector_norm

from .defaults import (
    DEFAULT_CTMRG_BOUNDARY_METHOD,
    DEFAULT_CTMRG_ENV_METHOD,
    DEFAULT_SU_INITIAL_METHOD,
)
from .objects import BondOperators, BondWeights, Config, Environment, EnvSites
from .peps import TensorSites
from .simple_update import simple_update_gates, simple_update_sweep
from .tilings import Site, UnitCellCoord

type InitMethod = Literal["random", "ones"]
type EnvInitMethod = InitMethod | Literal["from_bulk"]
_InitMethodChoices = ", ".join(repr(name) for name in get_args(InitMethod.__value__))


def initial_a(config: Config, method: InitMethod = DEFAULT_SU_INITIAL_METHOD) -> Tensor:
    D, d = config.D, config.d
    if method == "random":
        a = rand(D,D,D,D,d)
    elif method == "ones":
        a = ones(D,D,D,D,d)
    else:
        raise ValueError(f"Unknown initialization method {method!r}. Expected one of {_InitMethodChoices}.")
    return a / vector_norm(a)


def initial_a_sites(config: Config, sites_coords: tuple[Site, ...], method: InitMethod = DEFAULT_SU_INITIAL_METHOD) -> TensorSites:
    return {site: initial_a(config, method=method) for site in sites_coords}


def initial_bond_weights(a_sites: TensorSites, method: InitMethod = DEFAULT_SU_INITIAL_METHOD) -> BondWeights:
    bond_weights = {}
    for site, a in a_sites.items():
        for direction, axis in (("r", 0), ("d", 3)):
            D = a.shape[axis]
            if method == "random":
                weight = rand(D)
            elif method == "ones":
                weight = ones(D)
            else:
                raise ValueError(f"Unknown initialization method {method!r}. Expected one of {_InitMethodChoices}.")
            bond_weights[(site, direction)] = weight / vector_norm(weight)
    return bond_weights


def initial_simple_update_state(config: Config, sites_coords: tuple[Site, ...], method: InitMethod = DEFAULT_SU_INITIAL_METHOD) -> tuple[TensorSites, BondWeights]:
    a_sites = initial_a_sites(config, sites_coords, method=method)
    bond_weights = initial_bond_weights(a_sites, method=method)
    return a_sites, bond_weights


def initial_a_sites_from_lower_D(a_sites: TensorSites, D: int, epsilon: float = 1e-3) -> TensorSites:
    """Expand site tensors from lower D, adding noise in new components."""
    D_old = next(iter(a_sites.values())).shape[0]
    if D <= D_old:
        raise ValueError(f"D={D} must be > D_old={D_old}.")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative.")
    a_sites_new = {}
    for site, a in a_sites.items():
        a_new = a.new_zeros((D, D, D, D, a.shape[-1]))
        a_new[:D_old, :D_old, :D_old, :D_old, :] = a
        noise = torch.randn_like(a_new)
        noise[:D_old, :D_old, :D_old, :D_old, :] = 0
        noise /= vector_norm(noise)
        a_new += epsilon * noise
        a_new /= vector_norm(a_new)
        a_sites_new[site] = a_new
    return a_sites_new


def initial_bond_weights_from_lower_D(a_sites: TensorSites, bond_weights: BondWeights, D: int, epsilon: float = 1e-3) -> BondWeights:
    """Expand bond weights, initializing new entries to small positive values."""
    D_old = next(iter(a_sites.values())).shape[0]
    if D <= D_old:
        raise ValueError(f"D={D} must be > D_old={D_old}.")
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative.")
    bond_weights_new: BondWeights = {}
    for bond, weights in bond_weights.items():
        weights_new = weights.new_zeros(D)
        weights_new[:D_old] = weights
        weights_new[D_old:] = epsilon * weights.max() * (0.5 + torch.rand_like(weights_new[D_old:]))
        weights_new /= vector_norm(weights_new)
        bond_weights_new[bond] = weights_new
    return bond_weights_new


def initial_state_from_lower_D_padding(a_sites: TensorSites, bond_weights: BondWeights, D: int, epsilon: float = 1e-3) -> tuple[TensorSites, BondWeights]:
    weights_new = initial_bond_weights_from_lower_D(a_sites, bond_weights, D, epsilon=epsilon)
    a_sites_new = initial_a_sites_from_lower_D(a_sites, D, epsilon=epsilon)
    return a_sites_new, weights_new


# def initial_state_from_lower_D_svd(a_sites: TensorSites, bond_weights: BondWeights, D: int, unitcell_coord: UnitCellCoord, H: BondOperators) -> tuple[TensorSites, BondWeights]:
#     raise NotImplementedError("Lower-D SVD initialization is not implemented yet.")

def initial_state_from_lower_D_svd(a_sites: TensorSites, bond_weights: BondWeights, D: int, unitcell_coord: UnitCellCoord, H: BondOperators, *, tau: float) -> tuple[TensorSites, BondWeights]:
    """Grow the virtual bonds with one simple-update sweep."""
    if not a_sites or not bond_weights:
        raise ValueError("Cannot expand an empty PEPS.")
    a = next(iter(a_sites.values()))
    D_old, d = a.shape[0], a.shape[-1]
    if D <= D_old:
        raise ValueError(f"D={D} must be > D_old={D_old}.")
    if not isfinite(tau) or tau <= 0:
        raise ValueError("SVD initialization requires a finite positive tau.")
    G = simple_update_gates(H, d, tau)
    a_sites_new = a_sites.copy()
    bond_weights_new = bond_weights.copy()
    simple_update_sweep(a_sites_new, bond_weights_new, unitcell_coord, G, D_out=D)
    return a_sites_new, bond_weights_new



def initial_boundary(config: Config, method: InitMethod = DEFAULT_CTMRG_BOUNDARY_METHOD) -> Tensor:
    """Build the initial weight vector for a fused virtual leg."""
    D2 = config.D2
    if method == "ones":
        return ones(D2)
    elif method == "random":
        return rand(D2)
    else:
        raise ValueError(f"Unknown initialization method {method!r}. Expected one of {_InitMethodChoices}.")


def initial_env(delta: Tensor, A: Tensor, config: Config, method: EnvInitMethod = DEFAULT_CTMRG_ENV_METHOD) -> Environment:
    D2 = config.D2
    chi = config.chi
    if method == "from_bulk":
        C0 = torch.einsum("ijkl,k,l->ij", A, delta, delta)
        T0 = torch.einsum("k,ijkl->lij", delta, A)
        if chi <= D2:
            C = C0[:chi, :chi].clone()
            T = T0[:chi, :, :chi].clone()
        else:
            C = A.new_zeros((chi, chi))
            T = A.new_zeros((chi, D2, chi))
            C[:D2, :D2] = C0
            T[:D2, :, :D2] = T0
    elif method == "random":
        C = rand(chi,chi)
        T = rand(chi,D2,chi)
    elif method == "ones":
        C = ones(chi,chi)
        T = ones(chi,D2,chi)
    else:
        raise ValueError(f"Unknown initialization method {method!r}. Expected 'from_bulk', 'ones' or 'random'.")
    C_norm, T_norm = vector_norm(C), vector_norm(T)
    C /= C_norm
    T /= T_norm
    env = Environment(C,C,C,C,T,T,T,T,config)
    # env = Environment(C.clone(),C.clone(),C.clone(),C.clone(),T.clone(),T.clone(),T.clone(),T.clone(),config)
    # Becareful here to indeed replace C's and T's with new tensors and not change them in place. In case of doubt replace with .clone() version.
    return env


def initial_env_sites(A_sites: TensorSites, delta: Tensor, config: Config, method: EnvInitMethod = DEFAULT_CTMRG_ENV_METHOD) -> EnvSites:
    return {site : initial_env(delta, A, config, method=method) for site, A in A_sites.items()}
