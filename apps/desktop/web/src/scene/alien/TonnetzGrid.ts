export type ChordQuality =
  | 'maj'
  | 'min'
  | 'maj7'
  | 'min7'
  | 'dom7'
  | 'm6'
  | 'dim7'
  | 'sus2'
  | 'sus4'
  | 'add9'
  | 'dom7sus4';

export type TensionPhase = 'home' | 'departing' | 'critical' | 'borrowed' | 'resolving';

export interface TonnetzHexKey {
  id: string;
  index: number;
  q: number;
  r: number;
  xNorm: number;
  zNorm: number;
  relPc: number;
  defaultQuality: ChordQuality;
  romanLabel: string;
  isBorrowed: boolean;
}

export interface ChordGeometry {
  hexIndices: number[];
  shapeType: 'major_tri' | 'minor_tri' | 'rhombus_7th' | 'borrowed_crimson';
  centroid: { x: number; z: number };
  symbol: string;
}

export interface MelodicPadDef {
  index: number;
  row: number; // 0 = high, 3 = accidentals / chromatic
  col: number; // 0..4
  relSemitone: number;
  symbol: string;
  isHomeRow: boolean;
  isAccidental: boolean;
}

export const PITCH_NAMES_SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
export const PITCH_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
const FLAT_KEY_TONICS = new Set([1, 3, 5, 8, 10]);

export function mod12(n: number): number {
  return ((n % 12) + 12) % 12;
}

export function prefersFlat(tonicPc: number, isMinor = false): boolean {
  if (isMinor) {
    return [0, 2, 3, 5, 7, 8, 10].includes(mod12(tonicPc));
  }
  return FLAT_KEY_TONICS.has(mod12(tonicPc));
}

export function pitchName(pc: number, useFlat = false): string {
  const idx = mod12(pc);
  return useFlat ? PITCH_NAMES_FLAT[idx] : PITCH_NAMES_SHARP[idx];
}

interface RawHexDef {
  q: number;
  r: number;
  defaultQuality: ChordQuality;
  romanLabel: string;
  isBorrowed?: boolean;
}

/**
 * 30-pad 100% symmetric vertical-oval honeycomb matching concept_topdown.jpg
 * (row counts: 3 + 4 + 5 + 6 + 5 + 4 + 3 = 30 pointy-top hexes centered on x_c = 0.5).
 * Euler Tonnetz formula: relPc(q, r) = mod12(7*q + 3*r).
 */
const RAW_HEX_GRID: RawHexDef[] = [
  // Row r = -3 (3 pads — top curved arch)
  { q: 1, r: -3, defaultQuality: 'min', romanLabel: '#v' },
  { q: 2, r: -3, defaultQuality: 'maj', romanLabel: 'V/vi' },
  { q: 3, r: -3, defaultQuality: 'min', romanLabel: '#ii' },

  // Row r = -2 (4 pads)
  { q: 0, r: -2, defaultQuality: 'dim7', romanLabel: '#iv°' },
  { q: 1, r: -2, defaultQuality: 'dom7', romanLabel: 'V/ii' },
  { q: 2, r: -2, defaultQuality: 'maj7', romanLabel: 'bVI' },
  { q: 3, r: -2, defaultQuality: 'maj', romanLabel: 'bIII' },

  // Row r = -1 (5 pads)
  { q: -1, r: -1, defaultQuality: 'min7', romanLabel: 'ii7' },
  { q: 0, r: -1, defaultQuality: 'min7', romanLabel: 'vi7' },
  { q: 1, r: -1, defaultQuality: 'min7', romanLabel: 'iii7' },
  { q: 2, r: -1, defaultQuality: 'dim7', romanLabel: 'vii°' },
  { q: 3, r: -1, defaultQuality: 'dom7', romanLabel: 'V/iii' },

  // Row r = 0 (6 pads — widest central diatonic spine)
  { q: -2, r: 0, defaultQuality: 'maj', romanLabel: 'bVII', isBorrowed: true },
  { q: -1, r: 0, defaultQuality: 'maj7', romanLabel: 'IVmaj7' },
  { q: 0, r: 0, defaultQuality: 'maj', romanLabel: 'I' },
  { q: 1, r: 0, defaultQuality: 'maj', romanLabel: 'V' },
  { q: 2, r: 0, defaultQuality: 'dom7', romanLabel: 'V/V' },
  { q: 3, r: 0, defaultQuality: 'dom7', romanLabel: 'V/ii' },

  // Row r = +1 (5 pads — modal mixture spine)
  { q: -2, r: 1, defaultQuality: 'maj7', romanLabel: 'bII', isBorrowed: true },
  { q: -1, r: 1, defaultQuality: 'm6', romanLabel: 'iv6', isBorrowed: true },
  { q: 0, r: 1, defaultQuality: 'min', romanLabel: 'i', isBorrowed: true },
  { q: 1, r: 1, defaultQuality: 'maj7', romanLabel: 'bVII', isBorrowed: true },
  { q: 2, r: 1, defaultQuality: 'dom7sus4', romanLabel: 'V7sus4' },

  // Row r = +2 (4 pads)
  { q: -2, r: 2, defaultQuality: 'maj', romanLabel: 'III', isBorrowed: true },
  { q: -1, r: 2, defaultQuality: 'maj', romanLabel: 'VII', isBorrowed: true },
  { q: 0, r: 2, defaultQuality: 'maj', romanLabel: 'bV', isBorrowed: true },
  { q: 1, r: 2, defaultQuality: 'dom7', romanLabel: 'V7' },

  // Row r = +3 (3 pads — nestled tightly above pressure bar & beside phase wheel)
  { q: -2, r: 3, defaultQuality: 'min', romanLabel: 'bvi', isBorrowed: true },
  { q: -1, r: 3, defaultQuality: 'min', romanLabel: 'biii', isBorrowed: true },
  { q: 0, r: 3, defaultQuality: 'dim7', romanLabel: 'vii°7', isBorrowed: true },
];

const SQRT3 = Math.sqrt(3);

export const TONNETZ_KEYS: TonnetzHexKey[] = RAW_HEX_GRID.map((def, index) => {
  const xNorm = SQRT3 * (def.q + def.r * 0.5) - 0.35;
  const zNorm = 1.5 * def.r + 0.12;
  const relPc = mod12(7 * def.q + 3 * def.r);
  return {
    id: `hex_${def.q}_${def.r}`,
    index,
    q: def.q,
    r: def.r,
    xNorm,
    zNorm,
    relPc,
    defaultQuality: def.defaultQuality,
    romanLabel: def.romanLabel,
    isBorrowed: Boolean(def.isBorrowed),
  };
});

export const CHORD_INTERVALS: Record<ChordQuality, number[]> = {
  maj: [0, 4, 7],
  min: [0, 3, 7],
  maj7: [0, 4, 7, 11],
  min7: [0, 3, 7, 10],
  dom7: [0, 4, 7, 10],
  m6: [0, 3, 7, 9],
  dim7: [0, 3, 6, 9],
  sus2: [0, 2, 7],
  sus4: [0, 5, 7],
  add9: [0, 4, 7, 2],
  dom7sus4: [0, 5, 7, 10],
};

export function normalizeChordQuality(raw: string): ChordQuality {
  const q = raw.trim().toLowerCase();
  if (q === 'major' || q === 'maj' || q === '') return 'maj';
  if (q === 'minor' || q === 'min' || q === 'm') return 'min';
  if (q === 'maj7' || q === 'major7') return 'maj7';
  if (q === 'min7' || q === 'm7' || q === 'minor7') return 'min7';
  if (q === 'dom7' || q === '7') return 'dom7';
  if (q === 'm6' || q === 'min6') return 'm6';
  if (q === 'dim7' || q === 'dim') return 'dim7';
  if (q === 'sus2') return 'sus2';
  if (q === 'sus4') return 'sus4';
  if (q === 'add9') return 'add9';
  if (q === 'dom7sus4' || q === '7sus4') return 'dom7sus4';
  return 'maj';
}

export function chordSuffix(quality: ChordQuality): string {
  switch (quality) {
    case 'maj':
      return '';
    case 'min':
      return 'm';
    case 'maj7':
      return 'maj7';
    case 'min7':
      return 'm7';
    case 'dom7':
      return '7';
    case 'm6':
      return 'm6';
    case 'dim7':
      return 'dim7';
    case 'sus2':
      return 'sus2';
    case 'sus4':
      return 'sus4';
    case 'add9':
      return 'add9';
    case 'dom7sus4':
      return '7sus4';
  }
}

export function buildChordTriggerFromHex(
  key: TonnetzHexKey,
  modifier: 'none' | 'parallel' | 'seventh' = 'none',
): {
  rootRelPc: number;
  quality: ChordQuality;
  isBorrowed: boolean;
} {
  let rootRelPc = key.relPc;
  let quality: ChordQuality = key.defaultQuality;
  let isBorrowed = key.isBorrowed;

  if (key.q === -1 && key.r === 1) {
    rootRelPc = 5;
    quality = modifier === 'parallel' ? 'maj7' : 'm6';
    isBorrowed = modifier !== 'parallel';
  } else if (key.q === 0 && key.r === 1) {
    rootRelPc = 0;
    quality = modifier === 'parallel' ? 'maj7' : 'min';
    isBorrowed = modifier !== 'parallel';
  } else if (key.q === 2 && key.r === 1) {
    rootRelPc = 7;
    quality = modifier === 'parallel' ? 'dom7' : 'dom7sus4';
    isBorrowed = false;
  } else if (modifier === 'parallel') {
    if (quality === 'maj' || quality === 'maj7' || quality === 'add9') {
      quality = 'min';
      isBorrowed = true;
    } else {
      quality = 'maj';
    }
  } else if (modifier === 'seventh') {
    if (quality === 'maj') quality = 'maj7';
    else if (quality === 'min') quality = 'min7';
  }

  return { rootRelPc, quality, isBorrowed };
}

export function resolveChordGeometry(
  rootRelPc: number,
  rawQuality: string,
  isBorrowed: boolean,
  tonicPc: number,
  isMinorPiece = false,
  previousCentroid?: { x: number; z: number } | null,
): ChordGeometry {
  const quality = normalizeChordQuality(rawQuality);
  const intervals = CHORD_INTERVALS[quality] ?? [0, 4, 7];
  const targetPcs = Array.from(new Set(intervals.map((i) => mod12(rootRelPc + i))));

  const candidatesPerPc = targetPcs.map((pc) => TONNETZ_KEYS.filter((k) => k.relPc === pc));
  const anchorX = previousCentroid ? previousCentroid.x * 0.45 : 0.35;
  const anchorZ = previousCentroid ? previousCentroid.z * 0.45 : -0.25;

  let bestTuple: TonnetzHexKey[] = [];
  let bestScore = Infinity;

  const search = (depth: number, current: TonnetzHexKey[]) => {
    if (depth === candidatesPerPc.length) {
      let spread = 0;
      let cx = 0;
      let cz = 0;
      for (const k of current) {
        cx += k.xNorm;
        cz += k.zNorm;
      }
      cx /= current.length;
      cz /= current.length;

      for (let i = 0; i < current.length; i++) {
        for (let j = i + 1; j < current.length; j++) {
          const dx = current[i].xNorm - current[j].xNorm;
          const dz = current[i].zNorm - current[j].zNorm;
          spread += dx * dx + dz * dz;
        }
      }

      const anchorDist = Math.hypot(cx - anchorX, cz - anchorZ);
      const score = spread * 3.2 + anchorDist * 1.15;
      if (score < bestScore) {
        bestScore = score;
        bestTuple = [...current];
      }
      return;
    }

    const list = candidatesPerPc[depth];
    for (const k of list) {
      if (current.some((c) => c.index === k.index)) continue;
      if (current.length > 0) {
        const d0 = Math.hypot(k.xNorm - current[0].xNorm, k.zNorm - current[0].zNorm);
        if (d0 > 5.8) continue;
      }
      current.push(k);
      search(depth + 1, current);
      current.pop();
    }
  };

  search(0, []);

  if (bestTuple.length === 0) {
    bestTuple = candidatesPerPc
      .map((list) => list[0])
      .filter((k): k is TonnetzHexKey => Boolean(k));
  }

  let cx = 0;
  let cz = 0;
  for (const k of bestTuple) {
    cx += k.xNorm;
    cz += k.zNorm;
  }
  if (bestTuple.length > 0) {
    cx /= bestTuple.length;
    cz /= bestTuple.length;
  }

  const ordered = [...bestTuple].sort(
    (a, b) => Math.atan2(a.zNorm - cz, a.xNorm - cx) - Math.atan2(b.zNorm - cz, b.xNorm - cx),
  );

  let shapeType: ChordGeometry['shapeType'] = 'major_tri';
  if (isBorrowed) {
    shapeType = 'borrowed_crimson';
  } else if (ordered.length >= 4) {
    shapeType = 'rhombus_7th';
  } else if (quality === 'min' || quality === 'dim7') {
    shapeType = 'minor_tri';
  }

  const flat = prefersFlat(tonicPc, isMinorPiece) || isBorrowed;
  const rootName = pitchName(mod12(tonicPc + rootRelPc), flat);
  const symbol = `${rootName}${chordSuffix(quality)}`;

  return {
    hexIndices: ordered.map((k) => k.index),
    shapeType,
    centroid: { x: cx, z: cz },
    symbol,
  };
}

/**
 * 20 Sculpted Ergonomic Obsidian Melodic Touch Pads (4 rows x 5 columns).
 * Complete 12-tone musical degree & accidental layout matching concept_topdown.jpg:
 *   Row 0 (High): 1̇ 2̇ 3̇ 5̇ 6̇
 *   Row 1 (Upper Home): 3 4 5 6 7
 *   Row 2 (Lower Home): 5̣ 6̣ 7̣ 1 2
 *   Row 3 (Accidentals): ♯1 ♭3 ♯4 ♭6 ♭7
 * ZERO QWERTY keyboard letters!
 */
export const MELODY_PADS_20: MelodicPadDef[] = [
  // Row 0 (Upper Octave)
  { index: 0, row: 0, col: 0, relSemitone: 12, symbol: '1̇', isHomeRow: false, isAccidental: false },
  { index: 1, row: 0, col: 1, relSemitone: 14, symbol: '2̇', isHomeRow: false, isAccidental: false },
  { index: 2, row: 0, col: 2, relSemitone: 16, symbol: '3̇', isHomeRow: false, isAccidental: false },
  { index: 3, row: 0, col: 3, relSemitone: 19, symbol: '5̇', isHomeRow: false, isAccidental: false },
  { index: 4, row: 0, col: 4, relSemitone: 21, symbol: '6̇', isHomeRow: false, isAccidental: false },

  // Row 1 (Upper Home Scale)
  { index: 5, row: 1, col: 0, relSemitone: 4, symbol: '3', isHomeRow: true, isAccidental: false },
  { index: 6, row: 1, col: 1, relSemitone: 5, symbol: '4', isHomeRow: true, isAccidental: false },
  { index: 7, row: 1, col: 2, relSemitone: 7, symbol: '5', isHomeRow: true, isAccidental: false },
  { index: 8, row: 1, col: 3, relSemitone: 9, symbol: '6', isHomeRow: true, isAccidental: false },
  { index: 9, row: 1, col: 4, relSemitone: 11, symbol: '7', isHomeRow: true, isAccidental: false },

  // Row 2 (Lower Home Scale)
  { index: 10, row: 2, col: 0, relSemitone: -5, symbol: '5̣', isHomeRow: false, isAccidental: false },
  { index: 11, row: 2, col: 1, relSemitone: -3, symbol: '6̣', isHomeRow: false, isAccidental: false },
  { index: 12, row: 2, col: 2, relSemitone: -1, symbol: '7̣', isHomeRow: false, isAccidental: false },
  { index: 13, row: 2, col: 3, relSemitone: 0, symbol: '1', isHomeRow: true, isAccidental: false },
  { index: 14, row: 2, col: 4, relSemitone: 2, symbol: '2', isHomeRow: true, isAccidental: false },

  // Row 3 (Chromatic Accidentals ♯ / ♭)
  { index: 15, row: 3, col: 0, relSemitone: 1, symbol: '♯1', isHomeRow: false, isAccidental: true },
  { index: 16, row: 3, col: 1, relSemitone: 3, symbol: '♭3', isHomeRow: false, isAccidental: true },
  { index: 17, row: 3, col: 2, relSemitone: 6, symbol: '♯4', isHomeRow: false, isAccidental: true },
  { index: 18, row: 3, col: 3, relSemitone: 8, symbol: '♭6', isHomeRow: false, isAccidental: true },
  { index: 19, row: 3, col: 4, relSemitone: 10, symbol: '♭7', isHomeRow: false, isAccidental: true },
];

export function pad20ToMidi(pad: MelodicPadDef, tonicPc: number, octaveShift = 0): number {
  const raw = 72 + tonicPc + octaveShift * 12 + pad.relSemitone;
  return Math.max(21, Math.min(108, raw));
}

export function mapMidiToPad20(
  midi: number,
  tonicPc: number,
): { pad: MelodicPadDef; isChromatic: boolean } {
  const relSemitone = midi - (72 + tonicPc);
  const exact = MELODY_PADS_20.find((p) => p.relSemitone === relSemitone);
  if (exact) {
    return { pad: exact, isChromatic: exact.isAccidental };
  }

  const pc = mod12(relSemitone);
  const samePc = MELODY_PADS_20.filter((p) => mod12(p.relSemitone) === pc);
  if (samePc.length > 0) {
    samePc.sort(
      (a, b) => Math.abs(a.relSemitone - relSemitone) - Math.abs(b.relSemitone - relSemitone),
    );
    return { pad: samePc[0], isChromatic: samePc[0].isAccidental };
  }

  let best = MELODY_PADS_20[13];
  let bestDiff = Infinity;
  for (const p of MELODY_PADS_20) {
    const diff = Math.abs(p.relSemitone - relSemitone);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = p;
    }
  }
  return { pad: best, isChromatic: best.isAccidental };
}
