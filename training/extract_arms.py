# Extracts the four main approaching road arms from data/junction.osm, saves web/public/arms.json, and plots docs/arms.png.
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from load_junction import DEFAULT_RADIUS_M, load_clipped_junction_graph

TARGET_ARM_LENGTH_M = 250.0
MINOR_OR_LINK_HIGHWAYS = {
    "primary_link",
    "secondary_link",
    "tertiary_link",
    "trunk_link",
    "motorway_link",
    "service",
    "residential",
    "living_street",
    "footway",
    "path",
    "pedestrian",
    "track",
}


def normalize_tag(value: Any) -> str | None:
    """Normalize an OSM edge tag (string or list of strings) into a single string."""
    if value is None:
        return None
    if isinstance(value, list):
        return str(value[0]) if value else None
    return str(value)


def is_main_named_edge(data: dict[str, Any]) -> bool:
    """Return True if an edge belongs to a named main road rather than a slip lane or side street."""
    name = normalize_tag(data.get("name"))
    highway = normalize_tag(data.get("highway"))
    if not name or not highway:
        return False
    return highway not in MINOR_OR_LINK_HIGHWAYS


def edge_points_relative(
    graph: nx.MultiDiGraph,
    u: int,
    v: int,
    data: dict[str, Any],
    center_x: float,
    center_y: float,
) -> list[tuple[float, float]]:
    """Extract ordered (x, y) coordinates in meters relative to the signal node for edge (u, v)."""
    geom = data.get("geometry")
    if geom is not None:
        raw_coords = [(float(px), float(py)) for px, py in geom.coords]
    else:
        raw_coords = [
            (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
            (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
        ]
    return [(px - center_x, py - center_y) for px, py in raw_coords]


def polyline_length(points: list[tuple[float, float]]) -> float:
    """Compute cumulative Euclidean length in meters along a polyline."""
    return sum(
        math.hypot(x1 - x0, y1 - y0)
        for (x0, y0), (x1, y1) in zip(points, points[1:])
    )


def trim_polyline(
    points: list[tuple[float, float]], max_length: float
) -> list[tuple[float, float]]:
    """Truncate a polyline at `max_length` meters from its start, interpolating the final point."""
    if not points:
        return []
    trimmed = [points[0]]
    accumulated = 0.0
    for p_prev, p_next in zip(points, points[1:]):
        seg_len = math.hypot(p_next[0] - p_prev[0], p_next[1] - p_prev[1])
        if seg_len < 1e-9:
            continue
        if accumulated + seg_len >= max_length:
            ratio = (max_length - accumulated) / seg_len
            end_x = p_prev[0] + ratio * (p_next[0] - p_prev[0])
            end_y = p_prev[1] + ratio * (p_next[1] - p_prev[1])
            trimmed.append((end_x, end_y))
            return trimmed
        trimmed.append(p_next)
        accumulated += seg_len
    return trimmed


def compass_direction(dx: float, dy: float) -> str:
    """Convert an outward (dx, dy) vector in UTM meters to an 8-point compass direction."""
    # atan2(dx, dy) gives clockwise bearing in degrees from North (+Y).
    bearing = math.degrees(math.atan2(dx, dy)) % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int((bearing + 22.5) // 45.0) % 8
    return dirs[idx]


def slugify(label: str) -> str:
    """Convert a human-readable arm label into a lowercase snake_case identifier."""
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def trace_arm_outward(
    graph: nx.MultiDiGraph,
    start_node: int,
    first_neighbor: int,
    first_edge: dict[str, Any],
    center_x: float,
    center_y: float,
    target_length: float,
) -> tuple[str, list[tuple[float, float]]]:
    """Follow a main named road outward from the signal node up to `target_length` meters."""
    road_name = normalize_tag(first_edge.get("name")) or "Unnamed Road"
    points = edge_points_relative(
        graph, start_node, first_neighbor, first_edge, center_x, center_y
    )

    visited = {start_node, first_neighbor}
    curr = first_neighbor

    while polyline_length(points) < target_length:
        # Look for outgoing edges continuing along the same named main road.
        candidates = []
        for _, nxt, edge_data in graph.out_edges(curr, data=True):
            if nxt in visited:
                continue
            if is_main_named_edge(edge_data) and normalize_tag(edge_data.get("name")) == road_name:
                candidates.append((nxt, edge_data))

        if not candidates:
            break

        # If multiple candidates exist, pick the one straightest relative to current heading.
        if len(candidates) > 1 and len(points) >= 2:
            hx = points[-1][0] - points[-2][0]
            hy = points[-1][1] - points[-2][1]
            h_norm = math.hypot(hx, hy) or 1.0

            def alignment(item: tuple[int, dict[str, Any]]) -> float:
                nxt_node, _ = item
                nx_rel = float(graph.nodes[nxt_node]["x"]) - center_x
                ny_rel = float(graph.nodes[nxt_node]["y"]) - center_y
                vx = nx_rel - points[-1][0]
                vy = ny_rel - points[-1][1]
                v_norm = math.hypot(vx, vy) or 1.0
                return (hx * vx + hy * vy) / (h_norm * v_norm)

            nxt, edge_data = max(candidates, key=alignment)
        else:
            nxt, edge_data = candidates[0]

        seg_points = edge_points_relative(graph, curr, nxt, edge_data, center_x, center_y)
        # Skip duplicate joint point where previous edge ended and new edge begins.
        points.extend(seg_points[1:])
        visited.add(nxt)
        curr = nxt

    trimmed = trim_polyline(points, target_length)
    return road_name, trimmed


def assign_signal_phases(arms: list[dict[str, Any]]) -> None:
    """Assign phase 0 to the two roughly opposite arms of one road, and phase 1 to the other pair."""
    # Compute outward unit vector (from signal at (0,0) toward the far end at polyline[0]).
    unit_vectors = []
    for arm in arms:
        far_pt = arm["polyline"][0]
        norm = math.hypot(far_pt["x"], far_pt["y"]) or 1.0
        unit_vectors.append((far_pt["x"] / norm, far_pt["y"] / norm))

    # Prefer grouping two arms that share the same road name (e.g., MC Road NW & SE).
    by_name: dict[str, list[int]] = {}
    for idx, arm in enumerate(arms):
        by_name.setdefault(arm["road_name"], []).append(idx)

    phase0_pair: tuple[int, int] | None = None
    for indices in by_name.values():
        if len(indices) == 2:
            phase0_pair = (indices[0], indices[1])
            break

    # Fallback: pair the two arms whose outward vectors are closest to 180 degrees apart.
    if phase0_pair is None and len(arms) >= 2:
        best_dot = float("inf")
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                dot = (
                    unit_vectors[i][0] * unit_vectors[j][0]
                    + unit_vectors[i][1] * unit_vectors[j][1]
                )
                if dot < best_dot:
                    best_dot = dot
                    phase0_pair = (i, j)

    for idx, arm in enumerate(arms):
        arm["phase"] = 0 if phase0_pair and idx in phase0_pair else 1


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    osm_path = repo_root / "data" / "junction.osm"
    arms_json_path = repo_root / "web" / "public" / "arms.json"
    arms_png_path = repo_root / "docs" / "arms.png"

    # Step 1: Load the projected, 300 m clipped road graph via the shared load_junction helper.
    clipped = load_clipped_junction_graph(osm_path, radius=DEFAULT_RADIUS_M)
    graph = clipped.graph
    center_node = clipped.center_node
    center_x = clipped.center_x
    center_y = clipped.center_y

    # Step 2: Identify main named road edges leaving the signal node, ignoring side streets
    # and the one-way slip lane (highway=primary_link, unnamed).
    seed_edges = []
    for _, neighbor, edge_data in graph.out_edges(center_node, data=True):
        if is_main_named_edge(edge_data):
            seed_edges.append((neighbor, edge_data))
        else:
            print(
                f"Ignoring non-main edge {center_node} -> {neighbor}: "
                f"highway={edge_data.get('highway')}, name={edge_data.get('name')!r}"
            )

    # Step 3: Trace each arm outward ~250 m, then reverse so it runs from far end -> signal (0, 0).
    arms_out: list[dict[str, Any]] = []
    print("\nExtracted main arms:")
    for neighbor, edge_data in seed_edges:
        road_name, outward_points = trace_arm_outward(
            graph,
            center_node,
            neighbor,
            edge_data,
            center_x,
            center_y,
            TARGET_ARM_LENGTH_M,
        )
        far_x, far_y = outward_points[-1]
        direction = compass_direction(far_x, far_y)
        label = f"{road_name} {direction}"
        arm_id = slugify(label)
        length_m = round(polyline_length(outward_points), 3)

        # Reverse polyline so cars travel from index 0 (far end) toward index -1 (signal at 0, 0).
        approaching_points = list(reversed(outward_points))
        polyline_json = [
            {"x": round(px, 3), "y": round(py, 3)} for px, py in approaching_points
        ]

        print(
            f"  - {label} (id={arm_id}): road_name={road_name!r}, "
            f"length={length_m:.1f} m, points={len(polyline_json)}"
        )
        arms_out.append(
            {
                "id": arm_id,
                "label": label,
                "road_name": road_name,
                "length": length_m,
                "phase": 0,
                "polyline": polyline_json,
            }
        )

    # Step 4: Assign signal phases (phase 0 for opposite arms of one road, phase 1 for the other).
    assign_signal_phases(arms_out)
    for arm in arms_out:
        print(f"  Phase assignment: {arm['label']} -> phase {arm['phase']}")

    # Step 5: Export web/public/arms.json.
    arms_json_path.parent.mkdir(parents=True, exist_ok=True)
    arms_json_path.write_text(json.dumps({"arms": arms_out}, indent=2), encoding="utf-8")
    print(f"Exported {len(arms_out)} arms to {arms_json_path}")

    # Step 6: Plot all four arms in distinct colors with direction arrows and save docs/arms.png.
    arms_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))

    # Draw the full clipped road network lightly in the background for context.
    for u, v, data in graph.edges(data=True):
        bg_pts = edge_points_relative(graph, u, v, data, center_x, center_y)
        ax.plot(
            [p[0] for p in bg_pts],
            [p[1] for p in bg_pts],
            color="#cbd5e1",
            linewidth=1.0,
            zorder=1,
        )

    arm_colors = ["#2563eb", "#16a34a", "#ea580c", "#9333ea"]
    for idx, arm in enumerate(arms_out):
        color = arm_colors[idx % len(arm_colors)]
        pts = [(p["x"], p["y"]) for p in arm["polyline"]]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=3.0,
            label=f"{arm['label']} (Phase {arm['phase']}, {arm['length']:.0f} m)",
            zorder=3,
        )

        # Draw direction arrows along the polyline showing travel from far end -> signal.
        for frac in (0.35, 0.7):
            arrow_idx = max(0, min(len(pts) - 2, int(frac * (len(pts) - 1))))
            p0 = pts[arrow_idx]
            p1 = pts[arrow_idx + 1]
            mid_x = (p0[0] + p1[0]) / 2.0
            mid_y = (p0[1] + p1[1]) / 2.0
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            seg_len = math.hypot(dx, dy) or 1.0
            step = min(12.0, seg_len * 0.45)
            ax.annotate(
                "",
                xy=(mid_x + step * dx / seg_len, mid_y + step * dy / seg_len),
                xytext=(mid_x - step * dx / seg_len, mid_y - step * dy / seg_len),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=16),
                zorder=4,
            )

    # Mark the signalized intersection at (0, 0) in red.
    ax.scatter([0.0], [0.0], color="#e63946", s=110, zorder=5, label="Signal (0, 0)")
    ax.set_aspect("equal")
    ax.set_xlabel("X relative to signal (meters)")
    ax.set_ylabel("Y relative to signal (meters)")
    ax.set_title("Extracted Junction Approach Arms (Far End -> Signal)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.5, frameon=True)

    fig.savefig(arms_png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved arms plot to {arms_png_path}")


if __name__ == "__main__":
    main()
