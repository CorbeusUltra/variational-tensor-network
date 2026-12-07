"""Evaluate local observables from bond reduced density matrices."""

from torch import Tensor, eye

from .models import heisenberg_term, spin_x, spin_z


def expectation_from_rdm(rho: Tensor, operator: Tensor) -> Tensor:
    """Measure a two-site matrix operator using rho[s, t, S, T]."""
    size = rho.shape[0] * rho.shape[1]
    rho_matrix = rho.reshape(size, size)
    if operator.shape != rho_matrix.shape:
        raise ValueError(f"Expected operator.shape == {tuple(rho_matrix.shape)}, got {tuple(operator.shape)}.")
    return (rho_matrix * operator.mT).sum()



def magnetization_z(i: int, n_spins:int , rho: Tensor) -> float:
    S_z = spin_z(i, n_spins)
    return expectation_from_rdm(rho, S_z).item()

def magnetization_x(i: int, n_spins:int , rho: Tensor) -> float:
    S_x = spin_x(i, n_spins)
    return expectation_from_rdm(rho, S_x).item()

def spin_spin_correlation(i: int, j: int, n_spins: int, rho: Tensor) -> float :
    S_dot_S = heisenberg_term(i, j, n_spins)
    return expectation_from_rdm(rho, S_dot_S).item()


def dimer_state_weights(bond_rdm: Tensor) -> dict[str, float]:
    if bond_rdm.shape != (4, 4, 4, 4):
        raise ValueError("Expected a bond RDM for two dimers.")
    identity = eye(16, dtype=bond_rdm.dtype, device=bond_rdm.device)
    spin_1_z = spin_z(1, n=4).to(bond_rdm)
    spin_2_z = spin_z(2, n=4).to(bond_rdm)
    singlet = identity / 4 - heisenberg_term(1, 2, n=4).to(bond_rdm)
    triplet_plus = (identity / 2 + spin_1_z) @ (identity / 2 + spin_2_z)
    triplet_minus = (identity / 2 - spin_1_z) @ (identity / 2 - spin_2_z)
    triplet_zero = identity - singlet - triplet_plus - triplet_minus
    projectors = {"singlet": singlet, "triplet_plus": triplet_plus, "triplet_zero": triplet_zero, "triplet_minus": triplet_minus}
    return {name: expectation_from_rdm(bond_rdm, projector).item() for name, projector in projectors.items()}
