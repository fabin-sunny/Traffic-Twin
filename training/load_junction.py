# Loads data/junction.osm via OSMnx, projects to UTM, clips around the central signal node, plots the map, and exports web/public/junction.json.
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import osmnx as ox
from shapely.geometry import Point

DEFAULT_LANES = 1
DEFAULT_SPEED_KMH = 40.0
DEFAULT_RADIUS_M = 300.0


@dataclass
class ClippedJunction:
    """Container for the UTM-projected, clipped road graph and its center signal node."""

    graph: nx.MultiDiGraph
    center_node: int
    center_x: float
    center_y: float
    signal_ids: set[int]
    nodes_before: int
    edges_before: int


def parse_args() -> argparse.Namespace:
    """Parse command-line options for junction clipping."""
    parser = argparse.ArgumentParser(
        description="Load junction.osm, clip around the central signal node, plot, and export JSON."
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=DEFAULT_RADIUS_M,
        help=f"Clipping radius in meters around the signal node (default: {DEFAULT_RADIUS_M}).",
    )
    return parser.parse_args()


def parse_lanes(raw_lanes: Any) -> tuple[int, bool]:
    """Parse an OSM lanes tag into an integer count; returns (lanes, was_defaulted)."""
    if raw_lanes is None:
        return DEFAULT_LANES, True
    value = raw_lanes[0] if isinstance(raw_lanes, list) else raw_lanes
    match = re.search(r"\d+", str(value))
    if not match:
        return DEFAULT_LANES, True
    lanes = max(1, int(match.group(0)))
    return lanes, False


def parse_speed_kmh(raw_speed: Any) -> tuple[float, bool]:
    """Parse an OSM maxspeed tag into km/h; returns (speed_kmh, was_defaulted)."""
    if raw_speed is None:
        return DEFAULT_SPEED_KMH, True
    value = raw_speed[0] if isinstance(raw_speed, list) else raw_speed
    text = str(value).strip().lower()
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return DEFAULT_SPEED_KMH, True
    speed = float(match.group(0))
    if "mph" in text:
        speed *= 1.60934
    return round(speed, 2), False


def find_center_signal_node(
    graph_utm: nx.MultiDiGraph, signal_ids: set[int]
) -> int:
    """Return the signal node closest to the bounding-box center of the projected map."""
    xs = [float(data["x"]) for _, data in graph_utm.nodes(data=True)]
    ys = [float(data["y"]) for _, data in graph_utm.nodes(data=True)]
    map_center_x = (min(xs) + max(xs)) / 2.0
    map_center_y = (min(ys) + max(ys)) / 2.0

    candidates = signal_ids if signal_ids else set(graph_utm.nodes())
    return min(
        candidates,
        key=lambda node_id: math.hypot(
            float(graph_utm.nodes[node_id]["x"]) - map_center_x,
            float(graph_utm.nodes[node_id]["y"]) - map_center_y,
        ),
    )


def load_clipped_junction_graph(
    osm_path: Path, radius: float = DEFAULT_RADIUS_M
) -> ClippedJunction:
    """Load OSM XML, filter to road ways, project to UTM, and clip around the center signal node."""
    # Ensure name and highway edge tags are preserved during XML parsing and simplification.
    for tag in ("name", "highway"):
        if tag not in ox.settings.useful_tags_way:
            ox.settings.useful_tags_way.append(tag)

    # Step 1: Load data/junction.osm into a road graph using OSMnx.
    # Load unsimplified first so we can drop non-road ways (e.g. canals, buildings)
    # and preserve mid-block signal/junction nodes when simplifying geometry.
    graph = ox.graph_from_xml(osm_path, simplify=False, retain_all=True)
    non_road_edges = [
        (u, v, k)
        for u, v, k, data in graph.edges(keys=True, data=True)
        if not data.get("highway")
    ]
    graph.remove_edges_from(non_road_edges)
    graph.remove_nodes_from(list(nx.isolates(graph)))
    graph = ox.truncate.largest_component(graph, strongly=False)
    graph = ox.simplify_graph(graph, node_attrs_include=["highway", "junction"])
    print(
        f"Loaded road graph: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )

    # Step 2: Project the graph from lat/lon (EPSG:4326) to local UTM meters.
    graph_utm = ox.project_graph(graph)
    utm_crs = str(graph_utm.graph.get("crs", ""))
    print(f"Projected graph to UTM CRS: {utm_crs}")

    # Step 3: Identify traffic signal nodes and pick the one closest to map center.
    # If the OSM extract has no tagged traffic_signals (e.g., an unsignalized real-world
    # intersection), treat nodes tagged junction="yes" as signalized for simulation.
    signal_ids = {
        node_id
        for node_id, data in graph_utm.nodes(data=True)
        if data.get("highway") == "traffic_signals"
    }
    if not signal_ids:
        signal_ids = {
            node_id
            for node_id, data in graph_utm.nodes(data=True)
            if data.get("junction") == "yes"
        }
        print(
            "No highway=traffic_signals tags found; treating junction=yes "
            f"intersection node(s) as signalized: {sorted(signal_ids)}"
        )
    else:
        print(f"Identified {len(signal_ids)} traffic signal node(s): {sorted(signal_ids)}")

    center_node = find_center_signal_node(graph_utm, signal_ids)
    center_x = float(graph_utm.nodes[center_node]["x"])
    center_y = float(graph_utm.nodes[center_node]["y"])
    print(f"Using signal node {center_node} as junction center (0, 0)")

    # Step 4: Clip the graph to nodes within `radius` meters of the center signal node,
    # then keep only the connected component that contains it.
    nodes_before = graph_utm.number_of_nodes()
    edges_before = graph_utm.number_of_edges()

    clip_circle = Point(center_x, center_y).buffer(radius)
    graph_clipped = ox.truncate.truncate_graph_polygon(graph_utm, clip_circle)

    for component in nx.weakly_connected_components(graph_clipped):
        if center_node in component:
            graph_clipped = graph_clipped.subgraph(component).copy()
            break

    kept_signals = {n for n in signal_ids if n in graph_clipped}
    return ClippedJunction(
        graph=graph_clipped,
        center_node=center_node,
        center_x=center_x,
        center_y=center_y,
        signal_ids=kept_signals,
        nodes_before=nodes_before,
        edges_before=edges_before,
    )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    osm_path = repo_root / "data" / "junction.osm"
    map_path = repo_root / "docs" / "junction_map.png"
    json_path = repo_root / "web" / "public" / "junction.json"

    clipped = load_clipped_junction_graph(osm_path, radius=args.radius)
    graph_clipped = clipped.graph
    center_node = clipped.center_node
    center_x = clipped.center_x
    center_y = clipped.center_y
    signal_ids = clipped.signal_ids

    nodes_kept = graph_clipped.number_of_nodes()
    edges_kept = graph_clipped.number_of_edges()
    print(
        f"Clipped to {args.radius:.0f} m radius around {center_node}: "
        f"kept {nodes_kept} nodes (removed {clipped.nodes_before - nodes_kept}), "
        f"kept {edges_kept} edges (removed {clipped.edges_before - edges_kept})"
    )

    # Step 5: Plot the clipped graph with equal x/y scaling and signal node(s) in red.
    map_path.parent.mkdir(parents=True, exist_ok=True)
    node_colors = [
        "#e63946" if node_id in signal_ids else "#8d99ae"
        for node_id in graph_clipped.nodes()
    ]
    node_sizes = [
        60 if node_id in signal_ids else 14
        for node_id in graph_clipped.nodes()
    ]
    fig, ax = ox.plot_graph(
        graph_clipped,
        bgcolor="#ffffff",
        edge_color="#4a5568",
        edge_linewidth=1.1,
        node_color=node_colors,
        node_size=node_sizes,
        node_zorder=3,
        show=False,
        close=False,
    )
    ax.set_aspect("equal")
    ax.set_title(
        f"Junction Road Graph ({args.radius:.0f} m Radius, Signal in Red)",
        fontsize=12,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=f"Traffic signal ({len(signal_ids)})",
            markerfacecolor="#e63946",
            markersize=8,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Road node",
            markerfacecolor="#8d99ae",
            markersize=5,
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True)
    fig.savefig(map_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved map image to {map_path}")

    # Step 6: Export web/public/junction.json with coordinates relative to the signal node.
    nodes_out = [
        {
            "id": int(node_id),
            "x": round(float(data["x"]) - center_x, 3),
            "y": round(float(data["y"]) - center_y, 3),
            "is_signal": node_id in signal_ids,
        }
        for node_id, data in graph_clipped.nodes(data=True)
    ]

    defaulted_lanes = 0
    defaulted_speeds = 0
    edges_out = []

    for u, v, data in graph_clipped.edges(data=True):
        lanes, lanes_defaulted = parse_lanes(data.get("lanes"))
        speed_kmh, speed_defaulted = parse_speed_kmh(data.get("maxspeed"))
        if lanes_defaulted:
            defaulted_lanes += 1
        if speed_defaulted:
            defaulted_speeds += 1

        # Extract intermediate shape points (excluding u and v endpoints) for curved roads.
        geom = data.get("geometry")
        if geom is not None:
            coords = list(geom.coords)
            intermediate_points = [
                {
                    "x": round(float(px) - center_x, 3),
                    "y": round(float(py) - center_y, 3),
                }
                for px, py in coords[1:-1]
            ]
        else:
            intermediate_points = []

        edges_out.append(
            {
                "from": int(u),
                "to": int(v),
                "length": round(float(data.get("length", 0.0)), 3),
                "lanes": lanes,
                "speed_kmh": speed_kmh,
                "oneway": bool(data.get("oneway", False)),
                "points": intermediate_points,
            }
        )

    print(
        f"Defaulted missing values: {defaulted_lanes}/{len(edges_out)} edges used "
        f"default lanes ({DEFAULT_LANES}), {defaulted_speeds}/{len(edges_out)} edges "
        f"used default speed ({DEFAULT_SPEED_KMH} km/h)"
    )

    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "nodes": nodes_out,
        "edges": edges_out,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(nodes_out)} nodes and {len(edges_out)} edges to {json_path}")


if __name__ == "__main__":
    main()
