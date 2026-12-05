import * as THREE from 'three';

function smin(a: number, b: number, k = 0.55): number {
  const h = Math.max(k - Math.abs(a - b), 0) / k;
  return Math.min(a, b) - h * h * k * 0.25;
}

function smax(a: number, b: number, k = 0.55): number {
  return -smin(-a, -b, k);
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function gaussian2D(
  x: number,
  z: number,
  cx: number,
  cz: number,
  sx: number,
  sz: number,
): number {
  const dx = (x - cx) / sx;
  const dz = (z - cz) / sz;
  return Math.exp(-0.5 * (dx * dx + dz * dz));
}

function sdRoundedBox(
  px: number,
  pz: number,
  cx: number,
  cz: number,
  hx: number,
  hz: number,
  r: number,
): number {
  const qx = Math.abs(px - cx) - (hx - r);
  const qz = Math.abs(pz - cz) - (hz - r);
  return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0) - r;
}

function sdEllipse(
  px: number,
  pz: number,
  cx: number,
  cz: number,
  rx: number,
  rz: number,
): number {
  const nx = (px - cx) / rx;
  const nz = (pz - cz) / rz;
  const k0 = Math.hypot(nx, nz);
  if (k0 < 1e-6) return -Math.min(rx, rz);
  const k1 = Math.hypot(nx / rx, nz / rz);
  return (k0 * (k0 - 1)) / k1;
}

export interface DeckTransformSpec {
  x: number;
  y: number;
  z: number;
  tiltX: number;
  yawY: number;
}

export const LEFT_DECK_CENTER: DeckTransformSpec = {
  x: -4.46,
  y: 0.72,
  z: 0.14,
  tiltX: 0.088,
  yawY: 0.032,
};
export const LEFT_DECK_TILT_X = LEFT_DECK_CENTER.tiltX;
export const LEFT_DECK_YAW_Y = LEFT_DECK_CENTER.yawY;

export const RIGHT_DECK_CENTER: DeckTransformSpec = {
  x: 4.56,
  y: 0.70,
  z: 0.08,
  tiltX: 0.088,
  yawY: -0.055,
};
export const RIGHT_DECK_TILT_X = RIGHT_DECK_CENTER.tiltX;
export const RIGHT_DECK_YAW_Y = RIGHT_DECK_CENTER.yawY;

/**
 * Tightly-packed luxury honeycomb & curved-fan ergonomic layout matching
 * concept_hero_3q.jpg and concept_topdown.jpg (~88% deck density, ZERO overlap).
 */
export const HEX_SCALE = 0.49;
export const HEX_SPACING = 0.84; // center-to-center spacing
export const HEX_COLLAR_RADIUS = 0.454; // flat-to-flat 0.786, thick champagne-gold bezel
export const HEX_COLLAR_BEVEL = 0.014;
export const HEX_COLLAR_OUTER_RADIUS =
  HEX_COLLAR_RADIUS + HEX_COLLAR_BEVEL / Math.cos(Math.PI / 6); // ~0.470
export const HEX_CAP_RADIUS = 0.366; // smoked obsidian-sapphire domed glass cap
export const HEX_CAP_BEVEL = 0.022;
export const HEX_OFFSET_X = -0.5 * HEX_SPACING; // centers [3,4,5,6,5,4,3] symmetrically on x = 0
export const HEX_OFFSET_Z = -0.46; // fills upper/mid teardrop cleanly, leaving exact pocket for roller & bar

export const PHASE_WHEEL_X = -1.88;
export const PHASE_WHEEL_Z = 2.20;
export const PRESSURE_RIBBON_X = 0.26;
export const PRESSURE_RIBBON_Z = 2.64;

export const RIGHT_PAD_SPACING_X = 0.94;
export const RIGHT_PAD_SPACING_Z = 0.90;
export const RIGHT_PAD_W = 0.81;
export const RIGHT_PAD_D = 0.77;
export const RIGHT_PAD_BEVEL = 0.026;

export function hexLocalXZ(q: number, r: number): { x: number; z: number } {
  return {
    x: (q + r * 0.5) * HEX_SPACING + HEX_OFFSET_X,
    z: r * (Math.sqrt(3) * 0.5) * HEX_SPACING + HEX_OFFSET_Z,
  };
}

export interface RightPadPose {
  x: number;
  z: number;
  rotY: number;
}

/**
 * Ergonomic swept curved-fan arrangement matching the right wing in concept_topdown.jpg.
 */
export function rightPadLocalPose(row: number, col: number): RightPadPose {
  const u = (col - 2) / 2; // -1..+1
  const v = row - 1.5; // -1.5..+1.5
  const x = (col - 2) * RIGHT_PAD_SPACING_X;
  const curveZ = 0.24 * u * u + 0.16 * u - 0.08;
  const z = v * RIGHT_PAD_SPACING_Z + curveZ;
  const rotY = -0.105 * u;
  return { x, z, rotY };
}

export function rightPadLocalXZ(row: number, col: number): { x: number; z: number } {
  const p = rightPadLocalPose(row, col);
  return { x: p.x, z: p.z };
}

export function worldToDeckLocal(
  x: number,
  z: number,
  spec: DeckTransformSpec,
): { lx: number; lz: number; planeY: number } {
  const dx = x - spec.x;
  const dz = z - spec.z;
  const cy = Math.cos(spec.yawY);
  const sy = Math.sin(spec.yawY);
  const ct = Math.cos(spec.tiltX);
  const lx = dx * cy - dz * sy;
  const lz = (dx * sy + dz * cy) / ct;
  const planeY = spec.y - lz * Math.sin(spec.tiltX);
  return { lx, lz, planeY };
}

/**
 * Exact 2D signed distance of the left brushed champagne-gold teardrop plate.
 * Negative inside the brass bay, 0 on its exact curved boundary, positive outside.
 */
export function leftBaySignedDist(lx: number, lz: number): number {
  const dOval = sdEllipse(lx, lz, 0.0, -0.46, 2.76, 2.94);
  const dChin = sdRoundedBox(lx, lz, -0.28, 1.88, 2.18, 1.18, 0.56);
  return smin(dOval, dChin, 0.55);
}

/**
 * Exact 2D signed distance of the right swept curved-fan brushed-gold plate.
 */
export function rightBaySignedDist(lx: number, lz: number): number {
  const u = Math.max(-1.35, Math.min(1.35, lx / 2.0));
  const curveZ = 0.24 * u * u + 0.16 * u - 0.08;
  return sdRoundedBox(lx, lz - curveZ, 0.0, 0.0, 2.64, 2.08, 0.58);
}

export function leftBayNormalizedDist(lx: number, lz: number): number {
  return 1.0 + leftBaySignedDist(lx, lz) / 2.8;
}

export function rightBayNormalizedDist(lx: number, lz: number): number {
  return 1.0 + rightBaySignedDist(lx, lz) / 2.4;
}

export const CHASSIS_HALF_WIDTH = 8.58;

/**
 * Sculpted asymmetric piano-lacquer outer silhouette matching concept_topdown.jpg:
 * - Rounded pear-teardrop left lobe tightly wrapping the 30-hex honeycomb + roller chin
 * - High sweeping convex upper crown across the central domed bridge
 * - Tucked front waist framing the curved D-arch OLED bezel
 * - Balanced 360° walnut rim wrapping the swept ergonomic curved-fan right wing
 */
export function chassisContourZ(x: number): {
  zBack: number;
  zFront: number;
  halfWidthFactor: number;
} {
  const halfW = CHASSIS_HALF_WIDTH;
  const u = Math.max(-1, Math.min(1, x / halfW));
  const endTaper = Math.pow(Math.max(0, 1 - Math.pow(Math.abs(u), 6.0)), 0.38);

  const leftBack = -4.24 * Math.exp(-Math.pow(Math.abs(x + 4.48) / 4.08, 2.9));
  const centerBack = -4.18 * Math.exp(-Math.pow((x + 0.55) / 3.70, 2.0));
  const rightBack = -3.28 * Math.exp(-Math.pow(Math.abs(x - 4.72) / 4.22, 3.0));
  const zBackBase = smin(smin(leftBack, centerBack, 0.95), rightBack, 0.88);
  const zBack = smin(zBackBase, -1.25, 0.42) * endTaper - 0.14 * (1 - endTaper);

  const leftFront = 4.28 * Math.exp(-Math.pow(Math.abs(x + 4.95) / 4.24, 3.2));
  const centerWaist = 2.08 * Math.exp(-Math.pow((x - 0.05) / 2.85, 2.0));
  const rightFront = 3.82 * Math.exp(-Math.pow(Math.abs(x - 5.20) / 4.35, 3.2));
  const zFrontBase = smax(smax(leftFront, centerWaist, 0.88), rightFront, 0.88);
  const zFront = smax(zFrontBase, 1.30, 0.42) * endTaper + 0.14 * (1 - endTaper);

  return { zBack, zFront, halfWidthFactor: endTaper };
}

/**
 * Pure smooth Class-A outer shell height (before pocket milling) so the OLED arch
 * and lacquer dome stay silk-smooth without crease ripples.
 */
function chassisBaseArchY(x: number, z: number): number {
  const halfW = CHASSIS_HALF_WIDTH;
  const xNorm = Math.max(-1, Math.min(1, x / halfW));
  const { zBack, zFront } = chassisContourZ(x);
  const spanZ = Math.max(0.25, zFront - zBack);
  const uz = Math.max(0, Math.min(1, (z - zBack) / spanZ));

  const edgeX = 1 - Math.abs(xNorm);
  const edgeZ = Math.min(uz, 1 - uz) * 2;
  const edgeDist = smin(edgeX * 2.55, edgeZ, 0.24);

  const wedge = 0.72 - z * 0.088;
  const backBridgeArch = 1.44 * gaussian2D(x, z, -0.06, -1.78, 2.28, 1.62);
  const oledRamp = 0.34 * gaussian2D(x, z, 0.14, 0.12, 2.75, 1.48);
  const leftRim = 0.17 * gaussian2D(x, z, -4.46, -0.1, 3.45, 3.65);
  const rightRim = 0.17 * gaussian2D(x, z, 4.56, 0.05, 3.40, 2.85);
  // Broad gentle sculpting valleys (wide sigma prevents corrugated grid aliasing!)
  const leftCrease = -0.14 * gaussian2D(x, z, -1.58, -0.95, 0.68, 1.85);
  const rightCrease = -0.13 * gaussian2D(x, z, 1.94, -0.95, 0.68, 1.75);

  const rawH = wedge + backBridgeArch + oledRamp + leftRim + rightRim + leftCrease + rightCrease;
  const rimCurve = Math.pow(smoothstep(0.0, 0.22, edgeDist), 0.56);
  return 0.12 + Math.max(0.22, rawH - 0.12) * rimCurve;
}

/**
 * Class-A sculpted piano-lacquer top heightfield with ultra-smooth C2 milled brass pockets.
 */
export function chassisSurfaceY(x: number, z: number): number {
  let h = chassisBaseArchY(x, z);

  // Smooth wider C2 pocket transition (-0.04..0.52) prevents oblique heightfield stair-stepping
  const leftLocal = worldToDeckLocal(x, z, LEFT_DECK_CENTER);
  const leftSdf = leftBaySignedDist(leftLocal.lx, leftLocal.lz);
  const leftPocketMask = 1 - smoothstep(-0.04, 0.52, leftSdf);
  h = h * (1 - leftPocketMask) + smin(h, leftLocal.planeY - 0.148, 0.10) * leftPocketMask;

  const rightLocal = worldToDeckLocal(x, z, RIGHT_DECK_CENTER);
  const rightSdf = rightBaySignedDist(rightLocal.lx, rightLocal.lz);
  const rightPocketMask = 1 - smoothstep(-0.04, 0.52, rightSdf);
  h = h * (1 - rightPocketMask) + smin(h, rightLocal.planeY - 0.148, 0.10) * rightPocketMask;

  return Math.max(0.12, h);
}

export function buildSculptedChassisGeometry(): THREE.BufferGeometry {
  const segX = 256;
  const segZ = 148;
  const halfW = CHASSIS_HALF_WIDTH;

  const topVerts: number[] = [];
  const topUvs: number[] = [];
  const indices: number[] = [];

  for (let ix = 0; ix <= segX; ix++) {
    const ux = ix / segX;
    const xNorm = -Math.cos(ux * Math.PI);
    const x = xNorm * halfW;
    const { zBack, zFront } = chassisContourZ(x);

    for (let iz = 0; iz <= segZ; iz++) {
      const uz = iz / segZ;
      const z = zBack + (zFront - zBack) * uz;
      const y = chassisSurfaceY(x, z);
      topVerts.push(x, y, z);
      // Clean proportional horizontal grain UV across full walnut-lacquer unibody
      topUvs.push(((x + halfW) / (2 * halfW)) * 1.4, ((z + 4.4) / 8.8) * 1.1);
    }
  }

  const stride = segZ + 1;
  // 2-pass Taubin/Laplacian Y-smoothing on the interior top grid to guarantee Class-A mirror-smooth normals (zero diagonal mesh ripples!)
  const tmpY = new Float32Array((segX + 1) * stride);
  for (let pass = 0; pass < 2; pass++) {
    for (let ix = 0; ix <= segX; ix++) {
      for (let iz = 0; iz <= segZ; iz++) {
        tmpY[ix * stride + iz] = topVerts[(ix * stride + iz) * 3 + 1];
      }
    }
    for (let ix = 1; ix < segX; ix++) {
      for (let iz = 1; iz < segZ; iz++) {
        const c = ix * stride + iz;
        const avg =
          0.5 * tmpY[c] +
          0.125 * (tmpY[(ix - 1) * stride + iz] + tmpY[(ix + 1) * stride + iz] + tmpY[c - 1] + tmpY[c + 1]);
        topVerts[c * 3 + 1] = avg;
      }
    }
  }

  for (let ix = 0; ix < segX; ix++) {
    for (let iz = 0; iz < segZ; iz++) {
      const a = ix * stride + iz;
      const b = (ix + 1) * stride + iz;
      const c = (ix + 1) * stride + (iz + 1);
      const d = ix * stride + (iz + 1);
      indices.push(a, d, b);
      indices.push(b, d, c);
    }
  }

  const ringPts: Array<{ x: number; y: number; z: number }> = [];
  const getTopVert = (ix: number, iz: number) => {
    const idx = (ix * stride + iz) * 3;
    return { x: topVerts[idx], y: topVerts[idx + 1], z: topVerts[idx + 2] };
  };

  for (let ix = 0; ix <= segX; ix++) ringPts.push(getTopVert(ix, 0));
  for (let iz = 1; iz <= segZ; iz++) ringPts.push(getTopVert(segX, iz));
  for (let ix = segX - 1; ix >= 0; ix--) ringPts.push(getTopVert(ix, segZ));
  for (let iz = segZ - 1; iz >= 1; iz--) ringPts.push(getTopVert(0, iz));

  const skirtStartIdx = topVerts.length / 3;
  const skirtSteps = 6;

  for (let s = 0; s <= skirtSteps; s++) {
    const t = s / skirtSteps;
    const tuck = 1.0 - Math.sin(t * Math.PI * 0.5) * 0.032;
    for (const p of ringPts) {
      const y = p.y * (1 - t) + 0.01 * t;
      const px = p.x * tuck;
      const pz = p.z * tuck;
      topVerts.push(px, y, pz);
      topUvs.push(((px + halfW) / (2 * halfW)) * 1.4, ((pz + 4.4) / 8.8) * 1.1 + t * 0.05);
    }
  }

  const ringLen = ringPts.length;
  for (let s = 0; s < skirtSteps; s++) {
    const row0 = skirtStartIdx + s * ringLen;
    const row1 = skirtStartIdx + (s + 1) * ringLen;
    for (let i = 0; i < ringLen; i++) {
      const next = (i + 1) % ringLen;
      const a = row0 + i;
      const b = row0 + next;
      const c = row1 + next;
      const d = row1 + i;
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(topVerts, 3));
  geom.setAttribute('uv', new THREE.Float32BufferAttribute(topUvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

/**
 * Extracts a smooth closed 2D THREE.Shape along the zero-level set `sdf(lx, lz) = inset`
 * using polar bisection around an interior origin `(cx, cz)`.
 */
function extractSdfContourShape(
  sdf: (lx: number, lz: number) => number,
  cx: number,
  cz: number,
  inset: number,
  steps = 120,
): THREE.Shape {
  const shape = new THREE.Shape();
  for (let i = 0; i < steps; i++) {
    const theta = (i / steps) * Math.PI * 2;
    const dx = Math.cos(theta);
    const dz = Math.sin(theta);

    let lo = 0.2;
    let hi = 5.5;
    for (let iter = 0; iter < 22; iter++) {
      const mid = 0.5 * (lo + hi);
      if (sdf(cx + dx * mid, cz + dz * mid) < -inset) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const r = 0.5 * (lo + hi);
    const lx = cx + dx * r;
    const lz = cz + dz * r;
    // ExtrudeGeometry rotated -PI/2 around X maps (xShape, yShape) -> (x3d = xShape, z3d = -yShape)
    const yShape = -lz;
    if (i === 0) shape.moveTo(lx, yShape);
    else shape.lineTo(lx, yShape);
  }
  shape.closePath();
  return shape;
}

/**
 * Normalizes ExtrudeGeometry world-unit UVs cleanly into [0.02, 0.98] planar XZ space
 * so single-sheet brushed champagne-gold textures remain completely seamless.
 */
function normalizePlanarDeckUvs(geom: THREE.BufferGeometry): void {
  geom.computeBoundingBox();
  const bb = geom.boundingBox;
  const pos = geom.getAttribute('position');
  const uv = geom.getAttribute('uv');
  if (!bb || !pos || !uv) return;

  const spanX = Math.max(1e-4, bb.max.x - bb.min.x);
  const spanZ = Math.max(1e-4, bb.max.z - bb.min.z);
  for (let i = 0; i < pos.count; i++) {
    const u = 0.02 + 0.96 * ((pos.getX(i) - bb.min.x) / spanX);
    const v = 0.02 + 0.96 * ((pos.getZ(i) - bb.min.z) / spanZ);
    uv.setXY(i, u, v);
  }
  uv.needsUpdate = true;
}

/**
 * Left organic teardrop brushed champagne-gold bay plate.
 * Top surface sits cleanly at local y = 0.0 when positioned at y = -0.14.
 */
export function buildLeftBrassDeckGeometry(): THREE.ExtrudeGeometry {
  const shape = extractSdfContourShape(leftBaySignedDist, 0.0, 0.15, 0.024, 128);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: 0.116,
    bevelEnabled: true,
    bevelThickness: 0.024,
    bevelSize: 0.024,
    bevelSegments: 4,
    curveSegments: 20,
  });
  geom.rotateX(-Math.PI / 2);
  normalizePlanarDeckUvs(geom);
  return geom;
}

/**
 * Right swept curved-fan brushed champagne-gold bay plate.
 * Top surface sits cleanly at local y = 0.0 when positioned at y = -0.14.
 */
export function buildRightBrassDeckGeometry(): THREE.ExtrudeGeometry {
  const shape = extractSdfContourShape(rightBaySignedDist, 0.0, 0.0, 0.024, 128);
  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: 0.116,
    bevelEnabled: true,
    bevelThickness: 0.024,
    bevelSize: 0.024,
    bevelSegments: 4,
    curveSegments: 20,
  });
  geom.rotateX(-Math.PI / 2);
  normalizePlanarDeckUvs(geom);
  return geom;
}

export function buildCenterOledArchGeometry(): {
  screenGeom: THREE.BufferGeometry;
  bezelGeom: THREE.TubeGeometry;
} {
  const segU = 64;
  const segV = 36;
  const verts: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const rx = 1.54;
  const xOffset = 0.16;
  const zBottom = 1.48;
  const archSpanZ = 1.96;

  // Follow pure smooth arch shell (unaffected by side pocket recesses) so the gold D-arch bezel is razor-clean
  const sampleOledPoint = (u: number, v: number, lift = 0.026): THREE.Vector3 => {
    const xNorm = u * 2 - 1;
    const archH = Math.sqrt(Math.max(0, 1 - xNorm * xNorm));
    const x = xNorm * rx + xOffset;
    const zBotCurve = zBottom + 0.05 * (1 - xNorm * xNorm);
    const zTopCurve = zBotCurve - archSpanZ * Math.pow(archH, 0.88);
    const z = zBotCurve + (zTopCurve - zBotCurve) * v;
    const ySurf = Math.max(chassisSurfaceY(x, z), chassisBaseArchY(x, z) - 0.02);
    return new THREE.Vector3(x, ySurf + lift, z);
  };

  for (let iv = 0; iv <= segV; iv++) {
    const v = iv / segV;
    for (let iu = 0; iu <= segU; iu++) {
      const u = iu / segU;
      const p = sampleOledPoint(u, v, 0.024);
      verts.push(p.x, p.y, p.z);
      uvs.push(u, v);
    }
  }

  const stride = segU + 1;
  for (let iv = 0; iv < segV; iv++) {
    for (let iu = 0; iu < segU; iu++) {
      const a = iv * stride + iu;
      const b = iv * stride + (iu + 1);
      const c = (iv + 1) * stride + (iu + 1);
      const d = (iv + 1) * stride + iu;
      indices.push(a, b, d);
      indices.push(b, c, d);
    }
  }

  const screenGeom = new THREE.BufferGeometry();
  screenGeom.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  screenGeom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  screenGeom.setIndex(indices);
  screenGeom.computeVertexNormals();

  const rimPts: THREE.Vector3[] = [];
  for (let i = 0; i <= 56; i++) {
    rimPts.push(sampleOledPoint(i / 56, 1.0, 0.032));
  }
  for (let i = 55; i >= 0; i--) {
    rimPts.push(sampleOledPoint(i / 56, 0.0, 0.032));
  }
  const rimCurve = new THREE.CatmullRomCurve3(rimPts, true);
  // Razor-thin luxury brushed champagne-gold wire bezel matching concept_hero_3q.jpg
  const bezelGeom = new THREE.TubeGeometry(rimCurve, 140, 0.022, 12, true);

  return { screenGeom, bezelGeom };
}

export function buildRoundedKeyGeometry(
  width: number,
  depth: number,
  height: number,
  cornerRadius: number,
  bevelSize = 0.024,
): THREE.ExtrudeGeometry {
  const hw = width * 0.5;
  const hd = depth * 0.5;
  const r = Math.min(cornerRadius, hw * 0.45, hd * 0.45);
  const shape = new THREE.Shape();
  shape.moveTo(-hw + r, -hd);
  shape.lineTo(hw - r, -hd);
  shape.quadraticCurveTo(hw, -hd, hw, -hd + r);
  shape.lineTo(hw, hd - r);
  shape.quadraticCurveTo(hw, hd, hw - r, hd);
  shape.lineTo(-hw + r, hd);
  shape.quadraticCurveTo(-hw, hd, -hw, hd - r);
  shape.lineTo(-hw, -hd + r);
  shape.quadraticCurveTo(-hw, -hd, -hw + r, -hd);

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    bevelEnabled: true,
    bevelThickness: bevelSize,
    bevelSize,
    bevelSegments: 5,
    curveSegments: 10,
  });
  geom.rotateX(-Math.PI / 2);
  return geom;
}

export function buildHexPrismGeometry(
  radius: number,
  height: number,
  bevelSize = 0.018,
): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  const r = radius;
  const corners: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < 6; i++) {
    const a = (Math.PI / 3) * i - Math.PI / 2;
    corners.push({ x: Math.cos(a) * r, y: Math.sin(a) * r });
  }
  const roundFrac = 0.16;
  for (let i = 0; i < 6; i++) {
    const prev = corners[(i + 5) % 6];
    const curr = corners[i];
    const next = corners[(i + 1) % 6];
    const pInX = curr.x + (prev.x - curr.x) * roundFrac;
    const pInY = curr.y + (prev.y - curr.y) * roundFrac;
    const pOutX = curr.x + (next.x - curr.x) * roundFrac;
    const pOutY = curr.y + (next.y - curr.y) * roundFrac;
    if (i === 0) shape.moveTo(pInX, pInY);
    else shape.lineTo(pInX, pInY);
    shape.quadraticCurveTo(curr.x, curr.y, pOutX, pOutY);
  }
  shape.closePath();

  const geom = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    bevelEnabled: true,
    bevelThickness: bevelSize,
    bevelSize,
    bevelSegments: 5,
    curveSegments: 8,
  });
  geom.rotateX(-Math.PI / 2);
  return geom;
}
