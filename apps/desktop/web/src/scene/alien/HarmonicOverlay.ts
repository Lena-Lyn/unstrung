import * as THREE from 'three';
import type { ChordGeometry } from './TonnetzGrid';

/**
 * Luminous 3D Harmonic Geometry Overlay hovering directly over the 30 smoked-sapphire Tonnetz pads.
 * Renders:
 * - Current chord glowing laser triangle / rhombus (major = amber-gold apex-up, minor = cyan apex-down,
 *   7th/add9 = 4-vertex rhombus, borrowed = crimson-amber)
 * - Soft ghost echo of the previous chord
 * - Delicate dotted preview of the upcoming chord
 * - Glowing curved trajectory ribbon (`prev -> curr -> next`)
 */
export class HarmonicOverlay {
  public readonly group = new THREE.Group();

  private readonly activeGroup = new THREE.Group();
  private readonly prevGroup = new THREE.Group();
  private readonly nextGroup = new THREE.Group();
  private readonly ribbonGroup = new THREE.Group();

  private readonly hexPositions: THREE.Vector3[];
  private pulseTime = 0;
  private transitionAlpha = 0;
  private lastSignature = '';

  constructor(hexPositionsLocal: THREE.Vector3[]) {
    this.hexPositions = hexPositionsLocal;
    this.group.add(this.prevGroup, this.nextGroup, this.ribbonGroup, this.activeGroup);
  }

  private clearGroup(g: THREE.Group): void {
    while (g.children.length > 0) {
      const child = g.children.pop()!;
      if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
        child.geometry.dispose();
        const mat = child.material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else mat.dispose();
      }
    }
  }

  private colorForShape(shapeType: ChordGeometry['shapeType']): {
    core: number;
    halo: number;
    fill: number;
  } {
    switch (shapeType) {
      case 'borrowed_crimson':
        return { core: 0xffc6b8, halo: 0xff465a, fill: 0xff3b52 };
      case 'minor_tri':
        return { core: 0xdaf8ff, halo: 0x4ddbff, fill: 0x38c9ff };
      case 'rhombus_7th':
        return { core: 0xfff0cc, halo: 0x64e2ff, fill: 0xffbf58 };
      case 'major_tri':
      default:
        return { core: 0xfff3d4, halo: 0xffb84c, fill: 0xffa838 };
    }
  }

  private getPolygonPoints(geom: ChordGeometry, liftY: number): THREE.Vector3[] {
    return geom.hexIndices
      .map((idx) => this.hexPositions[idx])
      .filter((p): p is THREE.Vector3 => Boolean(p))
      .map((p) => new THREE.Vector3(p.x, p.y + liftY, p.z));
  }

  private getCentroidWorld(geom: ChordGeometry, liftY: number): THREE.Vector3 {
    const pts = this.getPolygonPoints(geom, liftY);
    const c = new THREE.Vector3();
    if (pts.length === 0) return c;
    for (const p of pts) c.add(p);
    return c.multiplyScalar(1 / pts.length);
  }

  private signatureFor(
    prev: ChordGeometry | null,
    curr: ChordGeometry | null,
    next: ChordGeometry | null,
  ): string {
    const fmt = (g: ChordGeometry | null) =>
      g ? `${g.shapeType}:${g.hexIndices.join(',')}` : 'none';
    return `${fmt(prev)}|${fmt(curr)}|${fmt(next)}`;
  }

  public setChords(
    prev: ChordGeometry | null,
    curr: ChordGeometry | null,
    next: ChordGeometry | null,
  ): void {
    const sig = this.signatureFor(prev, curr, next);
    if (sig === this.lastSignature) return;
    this.lastSignature = sig;

    this.clearGroup(this.activeGroup);
    this.clearGroup(this.prevGroup);
    this.clearGroup(this.nextGroup);
    this.clearGroup(this.ribbonGroup);
    this.transitionAlpha = 0;

    if (prev && prev.hexIndices.length >= 3) {
      const pts = this.getPolygonPoints(prev, 0.218);
      const colors = this.colorForShape(prev.shapeType);
      this.addLaserPolygon(this.prevGroup, pts, colors.halo, colors.fill, 0.011, 0.34, 0.05);
    }

    if (next && next.hexIndices.length >= 3) {
      const pts = this.getPolygonPoints(next, 0.210);
      const closed = [...pts, pts[0]];
      const lineGeom = new THREE.BufferGeometry().setFromPoints(closed);
      const lineMat = new THREE.LineDashedMaterial({
        color: 0xffd584,
        dashSize: 0.08,
        gapSize: 0.06,
        transparent: true,
        opacity: 0.48,
        depthWrite: false,
      });
      const line = new THREE.Line(lineGeom, lineMat);
      line.computeLineDistances();
      this.nextGroup.add(line);
    }

    if (curr && curr.hexIndices.length >= 3) {
      const pts = this.getPolygonPoints(curr, 0.24);
      const colors = this.colorForShape(curr.shapeType);
      this.addLaserPolygon(this.activeGroup, pts, colors.halo, colors.fill, 0.03, 0.56, 0.14);
      this.addLaserPolygon(this.activeGroup, pts, colors.core, colors.fill, 0.012, 1.0, 0.0);

      const nodeGeom = new THREE.SphereGeometry(0.048, 16, 16);
      for (const p of pts) {
        const nodeMat = new THREE.MeshBasicMaterial({
          color: colors.core,
          transparent: true,
          opacity: 0.96,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
          toneMapped: false,
        });
        const orb = new THREE.Mesh(nodeGeom.clone(), nodeMat);
        orb.position.copy(p);
        this.activeGroup.add(orb);
      }
      nodeGeom.dispose();
    }

    const walkPts: THREE.Vector3[] = [];
    if (prev) walkPts.push(this.getCentroidWorld(prev, 0.26));
    if (curr) walkPts.push(this.getCentroidWorld(curr, 0.34));
    if (next) walkPts.push(this.getCentroidWorld(next, 0.27));

    const deduped: THREE.Vector3[] = [];
    for (const wp of walkPts) {
      if (deduped.length === 0 || deduped[deduped.length - 1].distanceTo(wp) > 0.08) {
        deduped.push(wp);
      }
    }

    if (deduped.length >= 2) {
      const curvedPts: THREE.Vector3[] = [];
      for (let i = 0; i < deduped.length; i++) {
        curvedPts.push(deduped[i]);
        if (i < deduped.length - 1) {
          const mid = deduped[i].clone().lerp(deduped[i + 1], 0.5);
          mid.y += 0.18;
          curvedPts.push(mid);
        }
      }
      const curve = new THREE.CatmullRomCurve3(curvedPts);
      const ribbonGeom = new THREE.TubeGeometry(curve, 44, 0.014, 8, false);
      const isBorrowed = curr?.shapeType === 'borrowed_crimson';
      const ribbonMat = new THREE.MeshBasicMaterial({
        color: isBorrowed ? 0xff7882 : 0xffd788,
        transparent: true,
        opacity: 0.72,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      this.ribbonGroup.add(new THREE.Mesh(ribbonGeom, ribbonMat));
    }
  }

  private addLaserPolygon(
    target: THREE.Group,
    pts: THREE.Vector3[],
    edgeColor: number,
    fillColor: number,
    radius: number,
    opacity: number,
    fillOpacity: number,
  ): void {
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      if (a.distanceTo(b) < 0.02) continue;
      const lineCurve = new THREE.LineCurve3(a, b);
      const tubeGeom = new THREE.TubeGeometry(lineCurve, 4, radius, 8, false);
      const tubeMat = new THREE.MeshBasicMaterial({
        color: edgeColor,
        transparent: true,
        opacity,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      target.add(new THREE.Mesh(tubeGeom, tubeMat));
    }

    if (fillOpacity > 0.005 && pts.length >= 3) {
      const verts: number[] = [];
      for (let i = 1; i < pts.length - 1; i++) {
        verts.push(
          pts[0].x,
          pts[0].y - 0.008,
          pts[0].z,
          pts[i].x,
          pts[i].y - 0.008,
          pts[i].z,
          pts[i + 1].x,
          pts[i + 1].y - 0.008,
          pts[i + 1].z,
        );
      }
      const fillGeom = new THREE.BufferGeometry();
      fillGeom.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      const fillMat = new THREE.MeshBasicMaterial({
        color: fillColor,
        transparent: true,
        opacity: fillOpacity,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      });
      target.add(new THREE.Mesh(fillGeom, fillMat));
    }
  }

  public update(dt: number): void {
    this.pulseTime += dt;
    this.transitionAlpha = Math.min(1, this.transitionAlpha + dt * 5.2);

    const breath = 0.96 + Math.sin(this.pulseTime * 3.8) * 0.04;
    this.activeGroup.position.y = Math.sin(this.pulseTime * 2.5) * 0.008;
    this.activeGroup.scale.set(1, breath, 1);

    const ghostFade = Math.max(0.18, 1.0 - this.transitionAlpha * 0.65);
    this.prevGroup.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshBasicMaterial) {
        obj.material.opacity = Math.min(obj.material.opacity, 0.34 * ghostFade);
      }
    });
  }

  public dispose(): void {
    this.clearGroup(this.activeGroup);
    this.clearGroup(this.prevGroup);
    this.clearGroup(this.nextGroup);
    this.clearGroup(this.ribbonGroup);
  }
}
