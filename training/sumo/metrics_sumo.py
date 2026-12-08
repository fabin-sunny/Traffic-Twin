# Computes SUMO approach metrics (avg delay < 5 m/s + backlog wait + unfinished wait, avg queue, max queue, vehicles served, end backlog).
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SumoMetricsSummary:
    """Immutable summary of post-warmup SUMO intersection performance metrics."""

    avg_delay: float
    avg_queue: float
    max_queue: int
    vehicles_served: int
    end_backlog: int
    max_wait: float = 0.0

    # Backwards-compatible alias for `vehicles_served`.
    @property
    def throughput(self) -> int:
        return self.vehicles_served


class SumoMetricsCollector:
    """Collects per-step halting queues, approach+backlog delays (< 5 m/s), max queue, max wait, and throughput."""

    # Initializes thresholds and accumulators matching sim-core/src/metrics.rs definitions.
    # Ignores samples and crossings before `warmup_seconds` (300 s by default).
    def __init__(
        self,
        incoming_edges: list[str],
        dt: float = 0.1,
        halting_speed: float = 0.5,
        delay_speed: float = 5.0,
        warmup_seconds: float = 300.0,
    ) -> None:
        self.incoming_edges = incoming_edges
        self.dt = dt
        self.halting_speed = halting_speed
        self.delay_speed = delay_speed
        self.warmup_seconds = warmup_seconds

        self.pending_initial_delays: dict[str, float] = {}
        self.active_delays: dict[str, float] = {}
        self.halted_waits: dict[str, float] = {}
        self.last_halting_per_arm: list[int] = [0] * len(incoming_edges)
        self.queue_sum: int = 0
        self.sample_count: int = 0
        self.max_queue: int = 0
        self.post_warmup_max_wait: float = 0.0
        self.total_delay: float = 0.0
        self.completed_vehicles: int = 0
        self.throughput: int = 0
        self.total_discharged: int = 0

    # Clears all tracked vehicles and metric counters for a fresh episode reset.
    # Ensures state from previous episodes never leaks into a new evaluation run.
    def reset(self) -> None:
        self.pending_initial_delays.clear()
        self.active_delays.clear()
        self.halted_waits.clear()
        self.last_halting_per_arm = [0] * len(self.incoming_edges)
        self.queue_sum = 0
        self.sample_count = 0
        self.max_queue = 0
        self.post_warmup_max_wait = 0.0
        self.total_delay = 0.0
        self.completed_vehicles = 0
        self.throughput = 0
        self.total_discharged = 0

    # Records a newly inserted vehicle's pre-insertion backlog delay before its first SUMO tick.
    # Ensures time spent waiting in the blocked entry queue is counted identically to Rust sim-core.
    def register_inserted(self, veh_id: str, backlog_delay: float) -> None:
        self.pending_initial_delays[veh_id] = backlog_delay

    # Samples all incoming edges after one 0.1 s SUMO simulationStep() and updates metrics.
    # Returns (halting_per_arm, delayed_lt5_total, max_wait_s) using local wait tracking without per-car getWaitingTime IPC calls.
    def record_step(
        self,
        conn: Any,
        sim_time: float,
        collect_wait_penalty: bool = True,
        backlog_max_wait: float = 0.0,
    ) -> tuple[list[int], int, float]:
        halting_per_arm = [0] * len(self.incoming_edges)
        delayed_lt5_total = 0
        max_wait_s = backlog_max_wait
        current_vehs: set[str] = set()
        post_warmup = (sim_time + 1e-6) >= self.warmup_seconds

        for arm_idx, edge_id in enumerate(self.incoming_edges):
            veh_ids = conn.edge.getLastStepVehicleIDs(edge_id)
            for vid in veh_ids:
                current_vehs.add(vid)
                speed = float(conn.vehicle.getSpeed(vid))

                if speed < self.halting_speed:
                    halting_per_arm[arm_idx] += 1
                if speed < self.delay_speed:
                    delayed_lt5_total += 1
                if speed < 0.1:
                    wait_s = self.halted_waits.get(vid, 0.0) + self.dt
                    self.halted_waits[vid] = wait_s
                    if wait_s > max_wait_s:
                        max_wait_s = wait_s
                elif vid in self.halted_waits:
                    self.halted_waits[vid] = 0.0

                if vid in self.active_delays:
                    delay = self.active_delays[vid]
                else:
                    delay = self.pending_initial_delays.pop(vid, 0.0)
                if post_warmup and speed < self.delay_speed:
                    delay += self.dt
                self.active_delays[vid] = delay

        self.last_halting_per_arm = halting_per_arm

        # Any vehicle that was on an incoming edge last tick and left it now has crossed the stop line.
        crossed_ids = [vid for vid in self.active_delays if vid not in current_vehs]
        for vid in crossed_ids:
            delay_val = self.active_delays.pop(vid)
            self.halted_waits.pop(vid, None)
            self.total_discharged += 1
            if post_warmup:
                self.throughput += 1
                self.total_delay += delay_val
                self.completed_vehicles += 1

        if post_warmup:
            total_halting = sum(halting_per_arm)
            self.queue_sum += total_halting
            self.sample_count += 1
            if total_halting > self.max_queue:
                self.max_queue = total_halting
            if max_wait_s > self.post_warmup_max_wait:
                self.post_warmup_max_wait = max_wait_s

        return halting_per_arm, delayed_lt5_total, max_wait_s

    # Returns the number of vehicles currently on the four incoming approach edges (plus just-inserted buffer).
    # Used alongside total_discharged and pending backlog to verify exact vehicle conservation.
    def on_road_count(self) -> int:
        return len(self.active_delays) + len(self.pending_initial_delays)

    # Returns average delay in seconds across vehicles that crossed after the warmup period.
    # Matches Rust Metrics::avg_delay() (0.0 if no vehicles have completed yet).
    def avg_delay(self) -> float:
        if self.completed_vehicles == 0:
            return 0.0
        return self.total_delay / self.completed_vehicles

    # Returns mean total halting cars (< 0.5 m/s) per post-warmup tick across all four arms.
    # Matches Rust Metrics::avg_queue().
    def avg_queue(self) -> float:
        if self.sample_count == 0:
            return 0.0
        return self.queue_sum / self.sample_count

    # Returns average delay (seconds) across completed vehicles AND vehicles still waiting at run end.
    # Includes on-road waiting (< 5 m/s) so far plus post-warmup backlog wait time for every tracked car.
    def avg_delay_with_unfinished(
        self, end_time: float, pending_queues: list[deque[float]]
    ) -> float:
        unfinished_on_road = sum(self.active_delays.values()) + sum(
            self.pending_initial_delays.values()
        )
        backlog_wait = 0.0
        end_backlog = 0
        for q in pending_queues:
            end_backlog += len(q)
            for gen_t in q:
                effective_start = max(gen_t, self.warmup_seconds)
                if end_time > effective_start:
                    backlog_wait += end_time - effective_start

        denom = (
            self.completed_vehicles
            + len(self.active_delays)
            + len(self.pending_initial_delays)
            + end_backlog
        )
        if denom == 0:
            return 0.0
        return (self.total_delay + unfinished_on_road + backlog_wait) / denom

    # Returns immutable post-warmup metrics counting only completed vehicles (0 end_backlog).
    # Prefer summary_with_unfinished() at episode end so jammed runs include waiting vehicles.
    def summary(self) -> SumoMetricsSummary:
        return SumoMetricsSummary(
            avg_delay=self.avg_delay(),
            avg_queue=self.avg_queue(),
            max_queue=self.max_queue,
            vehicles_served=self.throughput,
            end_backlog=0,
            max_wait=self.post_warmup_max_wait,
        )

    # Returns immutable post-warmup metrics including unfinished on-road and pending-backlog vehicles.
    # Matches Rust Metrics::summary_with_unfinished() one-to-one.
    def summary_with_unfinished(
        self, end_time: float, pending_queues: list[deque[float]]
    ) -> SumoMetricsSummary:
        end_backlog = sum(len(q) for q in pending_queues)
        return SumoMetricsSummary(
            avg_delay=self.avg_delay_with_unfinished(end_time, pending_queues),
            avg_queue=self.avg_queue(),
            max_queue=self.max_queue,
            vehicles_served=self.throughput,
            end_backlog=end_backlog,
            max_wait=self.post_warmup_max_wait,
        )
