// The model ends at each stop line. Everything beyond it belongs only to the viewer.
import { sampleArmAt, type PreparedArm, type SampledPoint } from "./arms";

export const STOP_SETBACK = 11;
export const LANE_OFFSET = 2.05;
export const CAR_LENGTH = 4.5;
export interface VehiclePose extends SampledPoint {
  paint: number;
  speed: number;
}
interface Exit {
  arm: number;
  start: number;
  speed: number;
  paint: number;
}

export function laneAt(arm: PreparedArm, distance: number, inbound: boolean): SampledPoint {
  const p = sampleArmAt(arm, distance);
  // Blend normals around polyline vertices so the lane offset is continuous through bends.
  const a = sampleArmAt(arm, distance - 2),
    b = sampleArmAt(arm, distance + 2);
  const length = Math.hypot(b.x - a.x, b.y - a.y);
  const sign = inbound ? 1 : -1;
  const dx = sign * (length ? (b.x - a.x) / length : p.dx);
  const dy = sign * (length ? (b.y - a.y) / length : p.dy);
  return { x: p.x - dy * LANE_OFFSET, y: p.y + dx * LANE_OFFSET, dx, dy };
}

export function approachAt(arm: PreparedArm, frontPosition: number): SampledPoint {
  return laneAt(
    arm,
    Math.max(0, (frontPosition / arm.length) * (arm.totalLength - STOP_SETBACK) - CAR_LENGTH / 2),
    true,
  );
}

export class TrafficView {
  private leaders: { position: number; speed: number }[];
  private departed: number[];
  private exits: Exit[] = [];
  private opposite: number[];

  constructor(private arms: PreparedArm[]) {
    this.leaders = arms.map(() => ({ position: -1, speed: 0 }));
    this.departed = arms.map(() => 0);
    this.opposite = arms.map((arm, index) => {
      const incoming = laneAt(arm, arm.totalLength - STOP_SETBACK, true);
      let best = -Infinity,
        chosen = index;
      arms.forEach((other, j) => {
        if (j === index) return;
        const outgoing = laneAt(other, other.totalLength - STOP_SETBACK, false);
        const alignment = incoming.dx * outgoing.dx + incoming.dy * outgoing.dy;
        if (alignment > best) {
          best = alignment;
          chosen = j;
        }
      });
      return chosen;
    });
  }

  reset(): void {
    this.exits.length = 0;
    this.departed.fill(0);
    this.leaders.forEach((lead) => {
      lead.position = -1;
      lead.speed = 0;
    });
  }

  // Rust exports each approach in front-to-back order. At a single 0.1 s tick,
  // a leading position can drop only when that car has been discharged.
  observeTick(cars: Float32Array, time: number): void {
    let next = 0;
    this.arms.forEach((arm, index) => {
      const lead = this.leaders[index];
      const present = next < cars.length && cars[next] === index;
      const position = present ? cars[next + 1] : -1;
      if (lead.position >= 0 && position < lead.position - 0.01) {
        const paint = this.paint(index, 0);
        const elapsed = Math.min(0.1, (arm.length - lead.position) / Math.max(0.1, lead.speed));
        this.exits.push({
          arm: index,
          start: time - 0.1 + elapsed,
          speed: Math.max(1, lead.speed),
          paint,
        });
        this.departed[index]++;
      }
      lead.position = position;
      lead.speed = present ? cars[next + 2] : 0;
      while (next < cars.length && cars[next] === index) next += 3;
    });
    this.exits = this.exits.filter(
      (exit) => this.travel(exit, time) < this.arms[this.opposite[exit.arm]].totalLength + STOP_SETBACK,
    );
  }

  private paint(index: number, rank: number): number {
    return (index * 7 + (this.departed[index] + rank) * 5) % 11;
  }

  private travel(exit: Exit, time: number): number {
    const age = Math.max(0, time - exit.start);
    // Gently bring discharged cars to road speed to clear the illustrative exit lane.
    const initial = Math.min(exit.speed, 11.1);
    const ramp = Math.min(age, (11.1 - initial) / 1.2);
    return initial * ramp + 0.6 * ramp * ramp + (age - ramp) * 11.1;
  }

  poses(cars: Float32Array, time: number, fraction: number): VehiclePose[] {
    const ranked = this.arms.map(() => 0);
    const out: VehiclePose[] = [];
    for (let i = 0; i < cars.length; i += 3) {
      const index = cars[i],
        arm = this.arms[index];
      const speed = cars[i + 2];
      const p = approachAt(arm, Math.min(arm.length, cars[i + 1] + speed * fraction * 0.1));
      out.push({ ...p, speed, paint: this.paint(index, ranked[index]++) });
    }
    for (const exit of this.exits) {
      const arm = this.arms[exit.arm],
        opposite = this.arms[this.opposite[exit.arm]];
      const a = approachAt(arm, arm.length);
      const b = laneAt(opposite, opposite.totalLength - STOP_SETBACK, false);
      const span = Math.hypot(b.x - a.x, b.y - a.y);
      const travelled = this.travel(exit, time + fraction * 0.1);
      let pose: SampledPoint;
      if (travelled < span) {
        // Cubic Hermite bridge preserves lane headings at both ends.
        const t = travelled / span,
          u = 1 - t;
        const interpolate = (p: number, q: number, dp: number, dq: number) =>
          (1 + 2 * t) * u * u * p +
          t * u * u * span * dp +
          t * t * (3 - 2 * t) * q -
          t * t * u * span * dq;
        const tangent = (p: number, q: number, dp: number, dq: number) =>
          (6 * t * u * (q - p)) / span + u * (1 - 3 * t) * dp + t * (3 * t - 2) * dq;
        const dx = tangent(a.x, b.x, a.dx, b.dx),
          dy = tangent(a.y, b.y, a.dy, b.dy);
        const len = Math.hypot(dx, dy) || 1;
        pose = {
          x: interpolate(a.x, b.x, a.dx, b.dx),
          y: interpolate(a.y, b.y, a.dy, b.dy),
          dx: dx / len,
          dy: dy / len,
        };
      } else {
        const along = opposite.totalLength - STOP_SETBACK - (travelled - span);
        if (along < 0) continue;
        pose = laneAt(opposite, along, false);
      }
      out.push({ ...pose, speed: exit.speed, paint: exit.paint });
    }
    return out;
  }
}
