import * as THREE from 'three';

interface ActiveRipple {
  mesh: THREE.Mesh;
  age: number;
  maxAge: number;
  startScale: number;
  endScale: number;
  baseOpacity: number;
}

/**
 * Expanding luminous press ripple rings hovering cleanly above struck pads
 * on both the Left Tonnetz Wing and Right Melodic Wing.
 */
export class RippleRings {
  public readonly group = new THREE.Group();
  private readonly ringGeom: THREE.RingGeometry;
  private readonly ripples: ActiveRipple[] = [];
  private readonly maxRipples = 28;

  constructor(innerRadius = 0.26, outerRadius = 0.31) {
    this.ringGeom = new THREE.RingGeometry(innerRadius, outerRadius, 32);
    this.ringGeom.rotateX(-Math.PI / 2);
  }

  public spawn(
    x: number,
    y: number,
    z: number,
    colorHex: number,
    intensity = 1.0,
  ): void {
    if (this.ripples.length >= this.maxRipples) {
      const oldest = this.ripples.shift()!;
      this.group.remove(oldest.mesh);
      (oldest.mesh.material as THREE.Material).dispose();
    }

    const baseOpacity = Math.min(0.95, 0.55 + intensity * 0.4);
    const mat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: baseOpacity,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const mesh = new THREE.Mesh(this.ringGeom, mat);
    mesh.position.set(x, y, z);
    this.group.add(mesh);

    this.ripples.push({
      mesh,
      age: 0,
      maxAge: 0.68,
      startScale: 0.85,
      endScale: 2.15 + intensity * 0.45,
      baseOpacity,
    });
  }

  public update(dt: number): void {
    let writeIdx = 0;
    for (let i = 0; i < this.ripples.length; i++) {
      const r = this.ripples[i];
      r.age += dt;
      if (r.age >= r.maxAge) {
        this.group.remove(r.mesh);
        (r.mesh.material as THREE.Material).dispose();
        continue;
      }
      const t = r.age / r.maxAge;
      const eased = 1 - Math.pow(1 - t, 2.2);
      const s = r.startScale + (r.endScale - r.startScale) * eased;
      r.mesh.scale.setScalar(s);
      (r.mesh.material as THREE.MeshBasicMaterial).opacity =
        r.baseOpacity * Math.pow(1 - t, 1.55);
      this.ripples[writeIdx++] = r;
    }
    this.ripples.length = writeIdx;
  }

  public dispose(): void {
    for (const r of this.ripples) {
      this.group.remove(r.mesh);
      (r.mesh.material as THREE.Material).dispose();
    }
    this.ripples.length = 0;
    this.ringGeom.dispose();
  }
}
