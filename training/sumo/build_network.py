# Builds the SUMO junction network (nodes, edges, straight-only connections, netconvert), reads IDM parameters from sim-core, and inspects TraCI controlled link indices.
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import traci


# Reads the actual IDM and signal constants from sim-core Rust source files rather than hardcoding them.
# Guarantees the SUMO vehicle type and signal safety timings stay synchronized with the Rust engine.
def read_sim_core_params(repo_root: Path) -> dict[str, float]:
    sim_rs = (repo_root / "sim-core" / "src" / "sim.rs").read_text(encoding="utf-8")
    car_rs = (repo_root / "sim-core" / "src" / "car.rs").read_text(encoding="utf-8")
    signal_rs = (repo_root / "sim-core" / "src" / "signal.rs").read_text(encoding="utf-8")
    metrics_rs = (repo_root / "sim-core" / "src" / "metrics.rs").read_text(encoding="utf-8")

    def extract_const(text: str, name: str) -> float:
        match = re.search(rf"pub\s+const\s+{name}\s*:\s*f64\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*;", text)
        if not match:
            raise RuntimeError(f"Could not find Rust constant {name} in sim-core")
        return float(match.group(1))

    desired_kmh = extract_const(sim_rs, "DESIRED_SPEED_KMH")
    return {
        "step_length": extract_const(sim_rs, "FIXED_DT"),
        "desired_speed_kmh": desired_kmh,
        "desired_speed_mps": desired_kmh / 3.6,
        "min_gap": extract_const(sim_rs, "MIN_GAP_S0"),
        "tau": extract_const(sim_rs, "TIME_HEADWAY_T"),
        "accel": extract_const(sim_rs, "MAX_ACCEL_A"),
        "decel": extract_const(sim_rs, "COMFORT_DECEL_B"),
        "length": extract_const(car_rs, "DEFAULT_CAR_LENGTH"),
        "yellow_duration": extract_const(signal_rs, "DEFAULT_YELLOW_DURATION"),
        "all_red_duration": extract_const(signal_rs, "DEFAULT_ALL_RED_DURATION"),
        "min_green_duration": extract_const(signal_rs, "DEFAULT_MIN_GREEN_DURATION"),
        "halting_speed": extract_const(metrics_rs, "HALTING_SPEED_MPS"),
        "delay_speed": extract_const(metrics_rs, "DELAY_SPEED_MPS"),
        "warmup_seconds": extract_const(metrics_rs, "DEFAULT_WARMUP_SECONDS"),
    }


# Computes a 100 m outgoing endpoint continuing straight along the arm's final approach tangent.
# Keeps each straight-through movement collinear across the intersection so opposite arms don't cross.
def compute_outgoing_endpoint(
    arm: dict, arms: list[dict], out_length: float = 100.0
) -> tuple[float, float]:
    p0 = arm["polyline"][-2]
    p1 = arm["polyline"][-1]
    dx, dy = float(p1["x"]) - float(p0["x"]), float(p1["y"]) - float(p0["y"])
    norm = math.hypot(dx, dy) or 1.0
    return round(out_length * dx / norm, 3), round(out_length * dy / norm, 3)


# Generates SUMO .nod.xml, .edg.xml, .con.xml, and car_vtype.rou.xml from arms.json and sim-core params.
# Keeps only the four straight-through movements at the central traffic_light node (0, 0).
def write_plain_xml_files(
    sumo_dir: Path, arms: list[dict], params: dict[str, float]
) -> dict[str, Path]:
    nodes_root = ET.Element("nodes")
    ET.SubElement(
        nodes_root,
        "node",
        id="center",
        x="0.0",
        y="0.0",
        type="traffic_light",
    )

    edges_root = ET.Element("edges")
    conns_root = ET.Element("connections")
    speed_str = f"{params['desired_speed_mps']:.4f}"

    for arm in arms:
        arm_id = arm["id"]
        in_node_id = f"in_{arm_id}"
        out_node_id = f"out_node_{arm_id}"
        out_edge_id = f"out_{arm_id}"

        start_pt = arm["polyline"][0]
        ET.SubElement(
            nodes_root,
            "node",
            id=in_node_id,
            x=f"{start_pt['x']:.3f}",
            y=f"{start_pt['y']:.3f}",
            type="priority",
        )

        out_x, out_y = compute_outgoing_endpoint(arm, arms, out_length=100.0)
        ET.SubElement(
            nodes_root,
            "node",
            id=out_node_id,
            x=f"{out_x:.3f}",
            y=f"{out_y:.3f}",
            type="priority",
        )

        shape_str = " ".join(f"{pt['x']:.3f},{pt['y']:.3f}" for pt in arm["polyline"])
        ET.SubElement(
            edges_root,
            "edge",
            id=arm_id,
            **{"from": in_node_id},
            to="center",
            numLanes="1",
            speed=speed_str,
            shape=shape_str,
        )
        ET.SubElement(
            edges_root,
            "edge",
            id=out_edge_id,
            **{"from": "center"},
            to=out_node_id,
            numLanes="1",
            speed=speed_str,
        )
        ET.SubElement(
            conns_root,
            "connection",
            **{"from": arm_id},
            to=out_edge_id,
            fromLane="0",
            toLane="0",
            **{"pass": "true"},
        )

    nod_path = sumo_dir / "junction.nod.xml"
    edg_path = sumo_dir / "junction.edg.xml"
    con_path = sumo_dir / "junction.con.xml"

    for elem, path in [(nodes_root, nod_path), (edges_root, edg_path), (conns_root, con_path)]:
        tree = ET.ElementTree(elem)
        ET.indent(tree, space="  ")
        tree.write(path, encoding="utf-8", xml_declaration=True)

    # Write the shared IDM vehicle type definition using exact constants from sim-core.
    routes_root = ET.Element("routes")
    ET.SubElement(
        routes_root,
        "vType",
        id="car",
        carFollowModel="IDM",
        accel=f"{params['accel']:.4f}",
        decel=f"{params['decel']:.4f}",
        tau=f"{params['tau']:.4f}",
        minGap=f"{params['min_gap']:.4f}",
        length=f"{params['length']:.4f}",
        maxSpeed=speed_str,
        speedFactor="1",
        speedDev="0",
    )
    vtype_path = sumo_dir / "car_vtype.rou.xml"
    vtype_tree = ET.ElementTree(routes_root)
    ET.indent(vtype_tree, space="  ")
    vtype_tree.write(vtype_path, encoding="utf-8", xml_declaration=True)

    return {
        "nod": nod_path,
        "edg": edg_path,
        "con": con_path,
        "vtype": vtype_path,
    }


# Runs SUMO's netconvert tool to compile plain XML node/edge/connection files into junction.net.xml.
# Disables turnarounds so only the four explicitly defined straight-through movements exist.
def run_netconvert(xml_paths: dict[str, Path], net_path: Path) -> None:
    netconvert_bin = Path(sys.executable).parent / "netconvert"
    if not netconvert_bin.exists():
        netconvert_bin = Path("netconvert")

    cmd = [
        str(netconvert_bin),
        "--node-files",
        str(xml_paths["nod"]),
        "--edge-files",
        str(xml_paths["edg"]),
        "--connection-files",
        str(xml_paths["con"]),
        "--no-turnarounds",
        "true",
        "--output-file",
        str(net_path),
    ]
    subprocess.run(cmd, check=True)


# Inspects SUMO's generated traffic light link indices via traci.trafficlight.getControlledLinks.
# Prints the exact mapping so phase strings are constructed from verified link indices, never guessed.
def inspect_controlled_links(
    net_path: Path, vtype_path: Path, arms: list[dict], step_length: float
) -> list[dict]:
    sumo_bin = Path(sys.executable).parent / "sumo"
    if not sumo_bin.exists():
        sumo_bin = Path("sumo")

    traci.start(
        [
            str(sumo_bin),
            "--net-file",
            str(net_path),
            "--route-files",
            str(vtype_path),
            "--step-length",
            str(step_length),
            "--no-warnings",
            "true",
        ]
    )
    try:
        controlled_links = traci.trafficlight.getControlledLinks("center")
    finally:
        traci.close()

    arm_by_id = {arm["id"]: arm for arm in arms}
    mapping: list[dict] = []

    print("\nSUMO traci.trafficlight.getControlledLinks('center') mapping:")
    for link_idx, connections in enumerate(controlled_links):
        if not connections:
            continue
        in_lane, out_lane, via_lane = connections[0]
        edge_id = in_lane.rsplit("_", 1)[0]
        arm = arm_by_id[edge_id]
        entry = {
            "link_index": link_idx,
            "arm_id": edge_id,
            "arm_index": arms.index(arm),
            "label": arm["label"],
            "phase": arm["phase"],
            "in_lane": in_lane,
            "out_lane": out_lane,
            "via_lane": via_lane,
        }
        mapping.append(entry)
        print(
            f"  link[{link_idx}]: {in_lane} -> {out_lane} "
            f"(arm={arm['label']}, phase={arm['phase']})"
        )

    return mapping


# Writes junction_meta.json and default signal_program.add.xml derived from the verified link mapping.
# Lets junction_env.py, metrics_sumo.py, and tests look up link indices and sim-core params cleanly.
def write_signal_and_metadata(
    sumo_dir: Path,
    arms: list[dict],
    mapping: list[dict],
    params: dict[str, float],
) -> None:
    num_links = len(mapping)
    phase0_green = "".join("G" if m["phase"] == 0 else "r" for m in mapping)
    phase0_yellow = "".join("y" if m["phase"] == 0 else "r" for m in mapping)
    phase1_green = "".join("G" if m["phase"] == 1 else "r" for m in mapping)
    phase1_yellow = "".join("y" if m["phase"] == 1 else "r" for m in mapping)
    all_red = "r" * num_links

    # Write a reference static tlLogic program (the RL/safety wrapper controls states dynamically via TraCI).
    add_root = ET.Element("additional")
    tl = ET.SubElement(
        add_root,
        "tlLogic",
        id="center",
        type="static",
        programID="baseline_30s",
        offset="0",
    )
    for duration, state in [
        ("30", phase0_green),
        (str(int(params["yellow_duration"])), phase0_yellow),
        (str(int(params["all_red_duration"])), all_red),
        ("30", phase1_green),
        (str(int(params["yellow_duration"])), phase1_yellow),
        (str(int(params["all_red_duration"])), all_red),
    ]:
        ET.SubElement(tl, "phase", duration=duration, state=state)

    sig_path = sumo_dir / "signal_program.add.xml"
    sig_tree = ET.ElementTree(add_root)
    ET.indent(sig_tree, space="  ")
    sig_tree.write(sig_path, encoding="utf-8", xml_declaration=True)

    meta = {
        "params": params,
        "arms": [
            {
                "arm_index": idx,
                "id": arm["id"],
                "label": arm["label"],
                "length": arm["length"],
                "phase": arm["phase"],
            }
            for idx, arm in enumerate(arms)
        ],
        "controlled_links": mapping,
        "phase_strings": {
            "green_0": phase0_green,
            "yellow_0": phase0_yellow,
            "green_1": phase1_green,
            "yellow_1": phase1_yellow,
            "all_red": all_red,
        },
    }
    meta_path = sumo_dir / "junction_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved signal program to {sig_path}")
    print(f"Saved network metadata to {meta_path}")


# Orchestrates reading arms.json + sim-core constants, running netconvert, and inspecting TraCI links.
# Produces junction.net.xml and verified link-to-arm metadata for KaladyJunctionEnv.
def main() -> None:
    sumo_dir = Path(__file__).resolve().parent
    repo_root = sumo_dir.parent.parent
    arms_path = repo_root / "web" / "public" / "arms.json"
    net_path = sumo_dir / "junction.net.xml"

    arms = json.loads(arms_path.read_text(encoding="utf-8"))["arms"]
    params = read_sim_core_params(repo_root)
    print("Read IDM & signal parameters from sim-core:", params)

    xml_paths = write_plain_xml_files(sumo_dir, arms, params)
    run_netconvert(xml_paths, net_path)
    print(f"Generated SUMO network: {net_path}")

    mapping = inspect_controlled_links(
        net_path, xml_paths["vtype"], arms, params["step_length"]
    )
    write_signal_and_metadata(sumo_dir, arms, mapping, params)


if __name__ == "__main__":
    main()
