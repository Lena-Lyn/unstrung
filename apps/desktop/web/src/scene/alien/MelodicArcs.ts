import * as THREE from 'three';

interface ActiveMelodicArc {
  coreMesh: THREE.Mesh;
  haloMesh: THREE.Mesh;
  beadMesh: THREE.Mesh;
  curve: THREE.QuadraticBezierCurve3;
  age: number;
  maxAge: number;
}

export interface MelodicArcStrike {
  keyIndex: number;
  velocity: number;
  isChromatic: boolean;
  intervalSemitones: number | null;
}

/**
 * Floating 3D Parabolic Bezier Melodic Arcs over the 20 Right-Wing Obsidian Pads.
 * Dynamically adapts its core & halo hue to the active instrument palette.
 */
export class MelodicArcs {
  public readonly group = new THREE.Group();
  private arcs: ActiveMelodicArc[] = [];
  private readonly keyPositions: THREE.Vector3[];
  private prevChordKeys: number[] = [];
  private currentBurstKeys: number[] = [];
  private lastStrikeMs = 0;
  private readonly maxArcs = 18;

  private paletteCoreHex = 0xfff4d6;
  private paletteHaloHex = 0xffb946;

  constructor(keyPositionsLocal: THREE.Vector3[]) {
    this.keyPositions = keyPositionsLocal;
  }

  public setPaletteColors(coreHex: number, haloHex: number): void {
    this.paletteCoreHex = coreHex;
    this.paletteHaloHex = haloHex;
  }

  public onMelodyStrike(
    keyIndex: number,
    velocity: number,
    isChromatic: boolean,
    intervalSemitones: number | null,
  ): void {
    const now = performance.now();
    const endPos = this.keyPositions[keyIndex];
    if (!endPos) return;

    const isSameChordBurst = now - this.lastStrikeMs < 48 && this.currentBurstKeys.length > 0;
    this.lastStrikeMs = now;

    if (isSameChordBurst) {
      const partnerIdx = this.currentBurstKeys[this.currentBurstKeys.length - 1];
      const partnerPos = this.keyPositions[partnerIdx];
      if (partnerPos && partnerIdx !== keyIndex) {
        this.spawnArc(partnerPos, endPos, velocity * 0.85, isChromatic, 3, -0.14, true);
      }
      const prevIdx =
        this.prevChordKeys[Math.min(this.currentBurstKeys.length, this.prevChordKeys.length - 1)];
      if (prevIdx !== undefined && prevIdx !== keyIndex) {
        const startPos = this.keyPositions[prevIdx];
        if (startPos) {
          this.spawnArc(
            startPos,
            endPos,
            velocity,
            isChromatic,
            intervalSemitones ?? 3,
            this.currentBurstKeys.length * 0.12,
            false,
          );
        }
      }
      if (!this.currentBurstKeys.includes(keyIndex)) {
        this.currentBurstKeys.push(keyIndex);
      }
      return;
    }

    if (this.currentBurstKeys.length > 0) {
      this.prevChordKeys = [...this.currentBurstKeys];
    }
    const prevTop = this.prevChordKeys[0];
    if (prevTop !== undefined && prevTop !== keyIndex) {
      const startPos = this.keyPositions[prevTop];
      if (startPos) {
        this.spawnArc(startPos, endPos, velocity, isChromatic, intervalSemitones ?? 2, 0, false);
      }
    }
    this.currentBurstKeys = [keyIndex];
  }

  public onMelodyPolyphonyStrike(strikes: MelodicArcStrike[]): void {
    if (strikes.length === 0) return;
    if (strikes.length === 1) {
      const s = strikes[0];
      this.onMelodyStrike(s.keyIndex, s.velocity, s.isChromatic, s.intervalSemitones);
      return;
    }

    this.lastStrikeMs = performance.now();
    if (this.currentBurstKeys.length > 0) {
      this.prevChordKeys = [...this.currentBurstKeys];
    }

    const unique: MelodicArcStrike[] = [];
    const seen = new Set<number>();
    for (const s of strikes) {
      if (seen.has(s.keyIndex)) continue;
      seen.add(s.keyIndex);
      unique.push(s);
    }

    if (this.prevChordKeys.length > 0) {
      for (let i = 0; i < unique.length; i++) {
        const target = unique[i];
        const sourceIdx = this.prevChordKeys[Math.min(i, this.prevChordKeys.length - 1)];
        if (sourceIdx === undefined || sourceIdx === target.keyIndex) continue;
        const from = this.keyPositions[sourceIdx];
        const to = this.keyPositions[target.keyIndex];
        if (!from || !to) continue;
        this.spawnArc(
          from,
          to,
          target.velocity,
          target.isChromatic,
          target.intervalSemitones ?? 4,
          i * 0.14,
          false,
        );
      }
    }

    for (let i = 0; i < unique.length - 1; i++) {
      const a = this.keyPositions[unique[i].keyIndex];
      const b = this.keyPositions[unique[i + 1].keyIndex];
      if (a && b) {
        this.spawnArc(a, b, unique[i].velocity * 0.78, unique[i].isChromatic, 3, -0.16, true);
      }
    }

    this.currentBurstKeys = unique.map((u) => u.keyIndex);
  }

  public resetTrail(): void {
    this.prevChordKeys = [];
    this.currentBurstKeys = [];
  }

  private spawnArc(
    from: THREE.Vector3,
    to: THREE.Vector3,
    velocity: number,
    isChromatic: boolean,
    intervalSemitones: number,
    layerOffset: number,
    isChordBridge: boolean,
  ): void {
    if (this.arcs.length >= this.maxArcs) {
      const oldest = this.arcs.shift()!;
      this.disposeArc(oldest);
    }

    const p0 = from.clone().add(new THREE.Vector3(0, 0.22, 0));
    const p2 = to.clone().add(new THREE.Vector3(0, 0.22, 0));
    const dist = p0.distanceTo(p2);
    const absSemi = Math.abs(intervalSemitones);

    const apexHeight = isChordBridge
      ? 0.22 + Math.min(0.32, dist * 0.16)
      : 0.34 +
        Math.min(1.18, dist * 0.34 + absSemi * 0.055) * (0.78 + velocity * 0.32) +
        Math.max(0, layerOffset);

    const mid = p0.clone().lerp(p2, 0.5);
    mid.y += apexHeight;
    mid.z -= isChordBridge
      ? 0.02
      : 0.08 + Math.min(0.24, absSemi * 0.015) + layerOffset * 0.45;

    const curve = new THREE.QuadraticBezierCurve3(p0, mid, p2);

    const coreColor = isChordBridge
      ? 0xffe8b6
      : isChromatic
        ? 0xffd2be
        : this.paletteCoreHex;
    const haloColor = isChordBridge
      ? 0x72e0ff
      : isChromatic
        ? 0xff7866
        : this.paletteHaloHex;

    const coreRadius = isChordBridge ? 0.008 : 0.011;
    const haloRadius = isChordBridge ? 0.020 : 0.028;

    const coreGeom = new THREE.TubeGeometry(curve, 28, coreRadius, 8, false);
    const coreMat = new THREE.MeshBasicMaterial({
      color: coreColor,
      transparent: true,
      opacity: isChordBridge ? 0.78 : 0.96,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const coreMesh = new THREE.Mesh(coreGeom, coreMat);

    const haloGeom = new THREE.TubeGeometry(curve, 28, haloRadius, 8, false);
    const haloMat = new THREE.MeshBasicMaterial({
      color: haloColor,
      transparent: true,
      opacity: isChordBridge ? 0.30 : 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const haloMesh = new THREE.Mesh(haloGeom, haloMat);

    const beadGeom = new THREE.SphereGeometry(isChordBridge ? 0.028 : 0.042, 12, 12);
    const beadMat = new THREE.MeshBasicMaterial({
      color: isChordBridge ? 0xdcf8ff : 0xfff8e6,
      transparent: true,
      opacity: 1.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      toneMapped: false,
    });
    const beadMesh = new THREE.Mesh(beadGeom, beadMat);
    beadMesh.position.copy(p0);

    this.group.add(haloMesh, coreMesh, beadMesh);
    this.arcs.push({
      coreMesh,
      haloMesh,
      beadMesh,
      curve,
      age: 0,
      maxAge: isChordBridge ? 1.55 : 2.35,
    });
  }

  public update(dt: number): void {
    let writeIdx = 0;
    for (let i = 0; i < this.arcs.length; i++) {
      const arc = this.arcs[i];
      arc.age += dt;
      if (arc.age >= arc.maxAge) {
        this.disposeArc(arc);
        continue;
      }

      const lifeT = arc.age / arc.maxAge;
      const travelT = Math.min(1, arc.age / 0.36);
      const easedTravel = 1 - Math.pow(1 - travelT, 2.4);
      arc.curve.getPoint(easedTravel, arc.beadMesh.position);

      const fade = Math.pow(1 - lifeT, 1.55);
      (arc.coreMesh.material as THREE.MeshBasicMaterial).opacity = 0.94 * fade;
      (arc.haloMesh.material as THREE.MeshBasicMaterial).opacity = 0.42 * fade;
      (arc.beadMesh.material as THREE.MeshBasicMaterial).opacity =
        travelT < 1 ? 1.0 : Math.max(0, 1 - (arc.age - 0.36) * 2.2);
      const beadScale = travelT < 1 ? 1.0 : Math.max(0.2, 1 - (arc.age - 0.36) * 1.4);
      arc.beadMesh.scale.setScalar(beadScale);

      this.arcs[writeIdx++] = arc;
    }
    this.arcs.length = writeIdx;
  }

  private disposeArc(arc: ActiveMelodicArc): void {
    this.group.remove(arc.coreMesh, arc.haloMesh, arc.beadMesh);
    arc.coreMesh.geometry.dispose();
    (arc.coreMesh.material as THREE.Material).dispose();
    arc.haloMesh.geometry.dispose();
    (arc.haloMesh.material as THREE.Material).dispose();
    arc.beadMesh.geometry.dispose();
    (arc.beadMesh.material as THREE.Material).dispose();
  }

  public dispose(): void {
    for (const arc of this.arcs) this.disposeArc(arc);
    this.arcs = [];
  }
}
