import argparse
from pathlib import Path

from variational_tensor_network._utils.path import find_project_root
from variational_tensor_network.campaign import prepare_campaign, read_campaign, work_units
from variational_tensor_network.simulation.chi_scan import run_chi_scan
from variational_tensor_network.simulation.simple_update import is_usable_su_state, run_simple_update


def run_unit(output_dir: Path, config: dict, points: list[dict]) -> None:
    model = config["model"]["name"]
    tiling = config["model"]["tiling"]
    couplings = config["model"]["couplings"]
    su = config["su"]
    initialization = config["initialization"]
    schedule = tuple(tuple(stage) for stage in su["schedule"])
    previous_checkpoint = None
    for point in points:
        D, h = point["D"], point["h"]
        parameters = {model: {**couplings, "h": h}}
        method = initialization["method"]
        if previous_checkpoint is not None:
            method = "nearby_h"
        if method == "auto":
            method = None
        print(f"D={D} | h={h:g}", flush=True)
        checkpoint, state = run_simple_update(model, parameters, tiling, D, su["seed"], schedule, output_dir=output_dir, min_source_D=initialization["min_source_D"], max_sweeps=su["max_sweeps"], initialization=method, source_path=previous_checkpoint, sweep_direction=point["sweep_direction"])
        if not is_usable_su_state(state):
            print(f"Simple Update failed at D={D}, h={h:g}", flush=True)
            return
        run_chi_scan(model, parameters, tiling, D, su["seed"], output_dir=output_dir, su_state_path=checkpoint, **config["ctmrg"])
        previous_checkpoint = checkpoint



def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--prepare", action="store_true")
    commands.add_argument("--groups", type=Path)
    commands.add_argument("--task", nargs=2)
    args = parser.parse_args()
    if args.prepare:
        print(prepare_campaign(find_project_root(__file__)))
        return
    if args.groups is not None:
        config, points = read_campaign(args.groups)
        groups = {}
        for index, unit in enumerate(work_units(points)):
            D = unit[0]["D"]
            groups.setdefault(D, []).append(str(index))
        for D, indices in groups.items():
            print(D, config["scan"]["mode"], ",".join(indices))
        return
    if args.task:
        directory, index = args.task
        launch_dir = Path(directory)
        config, points = read_campaign(launch_dir)
        units = work_units(points)
        task_id = int(index)
        if not 0 <= task_id < len(units):
            parser.error(f"Invalid task index: {task_id}")
        run_unit(launch_dir.parent.parent, config, units[task_id])
        return
    launch_dir = prepare_campaign(find_project_root(__file__))
    config, points = read_campaign(launch_dir)
    campaign_dir = launch_dir.parent.parent
    print(f"Campaign: {campaign_dir} | points: {len(points)}", flush=True)
    for unit in work_units(points):
        run_unit(campaign_dir, config, unit)



if __name__ == "__main__":
    main()


# Legacy 

# def main() -> None:
#     root = find_project_root(__file__)
#     launch_dir = prepare_campaign(root)
#     config, points = read_campaign(launch_dir)
#     campaign_dir = launch_dir.parent.parent
#     print(f"Campaign: {campaign_dir} | points: {len(points)}", flush=True)
#     for unit in work_units(points):
#         run_unit(campaign_dir, config, unit)
