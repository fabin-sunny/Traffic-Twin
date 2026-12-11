/* tslint:disable */
/* eslint-disable */

/**
 * WASM-exported multi-arm junction world with signal state machine, safety enforcement, and metrics.
 */
export class World {
    free(): void;
    [Symbol.dispose](): void;
    arm_signal_color(arm_index: number): number;
    avg_delay(): number;
    avg_queue(): number;
    backlog_len(): number;
    buffer_len(): number;
    buffer_ptr(): number;
    car_count(): number;
    max_queue(): number;
    max_wait(): number;
    constructor(seed: number, arm_lengths: Float64Array | number[], arm_phases: Uint32Array | number[]);
    phase_state_label(): string;
    queue_length(): number;
    refresh_buffer(): void;
    reset(seed: number, scenario_id: number): void;
    seed(): bigint;
    /**
     * Selects controller mode (`0` = existing Rust controller, `2` = learned policy every 50 ticks, `3` = 5 s queue heuristic).
     */
    set_controller_mode(mode: number): void;
    set_green_duration(green_seconds: number): void;
    set_green_durations(green_a: number, green_b: number): void;
    /**
     * Sets the queue-difference threshold `k` used when `controller_mode == 3` (5 s queue heuristic).
     */
    set_heuristic5s_k(k: number): void;
    /**
     * Loads a binary policy (`KPOL` v1) for learned-mode inference; returns `true` on success.
     */
    set_policy(bytes: Uint8Array | number[]): boolean;
    set_scenario(scenario_id: number): void;
    step(): void;
    stop_line(arm_index: number): number;
    throughput(): number;
    time(): number;
    total_discharged(): number;
    total_generated(): number;
    total_inserted(): number;
    vehicles_served(): number;
}

export function greet(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_world_free: (a: number, b: number) => void;
    readonly greet: () => [number, number];
    readonly world_arm_signal_color: (a: number, b: number) => number;
    readonly world_avg_delay: (a: number) => number;
    readonly world_avg_queue: (a: number) => number;
    readonly world_backlog_len: (a: number) => number;
    readonly world_buffer_len: (a: number) => number;
    readonly world_buffer_ptr: (a: number) => number;
    readonly world_car_count: (a: number) => number;
    readonly world_max_queue: (a: number) => number;
    readonly world_max_wait: (a: number) => number;
    readonly world_new: (a: number, b: number, c: number, d: number, e: number) => number;
    readonly world_phase_state_label: (a: number) => [number, number];
    readonly world_queue_length: (a: number) => number;
    readonly world_refresh_buffer: (a: number) => void;
    readonly world_reset: (a: number, b: number, c: number) => void;
    readonly world_seed: (a: number) => bigint;
    readonly world_set_controller_mode: (a: number, b: number) => void;
    readonly world_set_green_duration: (a: number, b: number) => void;
    readonly world_set_green_durations: (a: number, b: number, c: number) => void;
    readonly world_set_heuristic5s_k: (a: number, b: number) => void;
    readonly world_set_policy: (a: number, b: number, c: number) => number;
    readonly world_set_scenario: (a: number, b: number) => void;
    readonly world_step: (a: number) => void;
    readonly world_stop_line: (a: number, b: number) => number;
    readonly world_throughput: (a: number) => number;
    readonly world_time: (a: number) => number;
    readonly world_total_discharged: (a: number) => number;
    readonly world_total_generated: (a: number) => number;
    readonly world_total_inserted: (a: number) => number;
    readonly world_vehicles_served: (a: number) => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
