// Shared arm polyline geometry types and arc-length sampling utilities for 2D and 3D renderers.

export interface Point2D {
  x: number;
  y: number;
}

export interface RawArm {
  id: string;
  label: string;
  road_name: string;
  length: number;
  phase: number;
  polyline: Point2D[];
}

export interface ArmsFile {
  arms: RawArm[];
}

export interface PreparedArm extends RawArm {
  cumulativeLengths: number[];
  totalLength: number;
}

export interface SampledPoint {
  x: number;
  y: number;
  dx: number;
  dy: number;
}

export async function loadArms(): Promise<PreparedArm[]> {
  const response = await fetch("/arms.json");
  if (!response.ok) {
    throw new Error(`Failed to load /arms.json: ${response.status}`);
  }
  const data = (await response.json()) as ArmsFile;
  return data.arms.map((arm) => {
    const cumulativeLengths = [0];
    let total = 0;
    for (let i = 1; i < arm.polyline.length; i++) {
      const p0 = arm.polyline[i - 1];
      const p1 = arm.polyline[i];
      total += Math.hypot(p1.x - p0.x, p1.y - p0.y);
      cumulativeLengths.push(total);
    }
    return { ...arm, cumulativeLengths, totalLength: total };
  });
}

export function sampleArmAt(arm: PreparedArm, distanceM: number): SampledPoint {
  const pts = arm.polyline;
  const cum = arm.cumulativeLengths;
  const clamped = Math.max(0, Math.min(distanceM, arm.totalLength));
  for (let i = 0; i < pts.length - 1; i++) {
    const startDist = cum[i];
    const endDist = cum[i + 1];
    if (clamped <= endDist || i === pts.length - 2) {
      const segLen = Math.max(1e-6, endDist - startDist);
      const t = Math.max(0, Math.min(1, (clamped - startDist) / segLen));
      const p0 = pts[i];
      const p1 = pts[i + 1];
      const segDx = p1.x - p0.x;
      const segDy = p1.y - p0.y;
      const norm = Math.hypot(segDx, segDy) || 1;
      return { x: p0.x + t * segDx, y: p0.y + t * segDy, dx: segDx / norm, dy: segDy / norm };
    }
  }
  return { x: pts[0].x, y: pts[0].y, dx: 1, dy: 0 };
}
