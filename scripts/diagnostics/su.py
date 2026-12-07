"""Run simple update and plot its convergence across a tau schedule."""

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.simulation.simple_update import run_simple_update


def main() -> None:
    model_name = "x_shastry_sutherland" # "heisenberg", "shastry_sutherland", "ffb", "x_shastry_sutherland"
    JD = 1.0
    J = JD *.25
    J1 = JD * .35
    J2 = JD * .25
    h = 1.9
    parameters_by_model = {
        "heisenberg":           {"J": J, "h": h},  # Expected energy per spin : −0.669441857(7) * J
        "shastry_sutherland":   {"JD": JD, "J": J, "h": h},  # Expected energy per spin : -3/8 * JD  valid for J/JD <≈ 0.429(6)
        "ffb":                  {"JD": JD, "J": J, "h": h},  # Expected energy per spin : -3/8 * JD  valid for J/JD <≈ 0,675(2)
        "x_shastry_sutherland": {"JD": JD, "J1": J1, "J2": J2, "h": h}, 
    }
    tiling_name = "abcd"  # "checkerboard", "abcd", "rectangle_2x3"
    D = 4
    seed = 0

    max_sweeps = 20000
    schedule = ((.01, 1e-6), (.005, 1e-7), (.001, 1e-8)) # schedule = ((.01, 1e-6),(.001, 1e-8)) # schedule = ((.1, 1e-7), (.01, 5e-8), (.005, 1e-8)) # schedule = ((.01, 1e-6), (.001, 1e-7)) # schedule = ((.001, 1e-7),) # schedule = ((.1, 1e-5), (.01, 1e-7), (.001, 1e-8))
    initialization = "random" # "lower_D_svd", "nearby_h", "random", "ones", "lower_D_padding"

    verbosity = 2
    show_fig = True
    save_fig = True

    output_dir = find_project_root(__file__) / "data" / "scratch" / "su"

    run_simple_update(model_name, parameters_by_model, tiling_name, D, seed, schedule, max_sweeps=max_sweeps, output_dir=output_dir, initialization=initialization, verbosity=verbosity, show_fig=show_fig, save_fig=save_fig)


if __name__ == "__main__":
    main()
