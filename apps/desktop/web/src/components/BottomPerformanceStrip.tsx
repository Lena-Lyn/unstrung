import React, { useMemo, useRef } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { useI18n } from '../i18n';
import type { ConcertPiece, ConductorTelemetry, HandRole } from '../types/protocol';

interface BottomPerformanceStripProps {
  activePiece: ConcertPiece | null;
  telemetry: ConductorTelemetry | null;
  activeNoteHands: ReadonlyMap<number, HandRole>;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onDirectNote: (midi: number, velocity: number, isNoteOn: boolean) => void;
}

const MIDI_MIN = 21;
const MIDI_MAX = 108;

function isBlackKey(midi: number): boolean {
  const pc = midi % 12;
  return pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
}

const HAND_CSS_CLASSES: Record<HandRole, string> = {
  left: 'piano-key--left',
  right: 'piano-key--right',
  ensemble: 'piano-key--ensemble',
  direct: 'piano-key--direct',
};

export const BottomPerformanceStrip: React.FC<BottomPerformanceStripProps> = ({
  activePiece,
  telemetry,
  activeNoteHands,
  collapsed,
  onToggleCollapse,
  onDirectNote,
}) => {
  const { t } = useI18n();
  const pointerHeldMidiRef = useRef<number | null>(null);

  const { whiteKeys, blackKeys } = useMemo(() => {
    const whites: Array<{ midi: number; whiteIdx: number }> = [];
    const blacks: Array<{ midi: number; leftPct: number }> = [];
    let whiteCount = 0;

    for (let m = MIDI_MIN; m <= MIDI_MAX; m++) {
      if (!isBlackKey(m)) {
        whites.push({ midi: m, whiteIdx: whiteCount });
        whiteCount++;
      } else {
        // Position black key cleanly over the boundary between whiteCount - 1 and whiteCount
        const boundaryPct = (whiteCount / 52) * 100;
        blacks.push({ midi: m, leftPct: boundaryPct });
      }
    }
    return { whiteKeys: whites, blackKeys: blacks };
  }, []);

  const activeSet = useMemo(
    () => new Set(telemetry?.activeMidiNotes ?? []),
    [telemetry?.activeMidiNotes],
  );

  const measureIdx = telemetry?.measureIndex ?? 0;
  const activeMeasure = activePiece?.measures[measureIdx];
  const sectionName =
    telemetry?.sectionName?.trim() ||
    activeMeasure?.sectionName?.trim() ||
    t.performanceStrip.sectionDefault;
  const causalNote =
    telemetry?.causalNote?.trim() ||
    activeMeasure?.causalNote?.trim() ||
    t.performanceStrip.causalNoteEmpty;
  const chordSymbol = telemetry?.chordSymbol?.trim() || '--';
  const romanNumeral = telemetry?.romanNumeral?.trim() || '';
  const chordBorrowed = Boolean(telemetry?.chordIsBorrowed);
  const tension = Math.max(0, Math.min(1, telemetry?.chordTension ?? 0));

  const leftRowColor = telemetry?.leftRowColor ?? 0;
  const rowColorText =
    leftRowColor > 0
      ? `${t.performanceStrip.rowColorOpen} (+1)`
      : leftRowColor < 0
        ? `${t.performanceStrip.rowColorRich} (-1)`
        : `${t.performanceStrip.rowColorScore} (0)`;

  const rightOctaveShift = telemetry?.rightOctaveShift ?? 0;
  const octaveText = rightOctaveShift > 0 ? `+${rightOctaveShift}` : `${rightOctaveShift}`;
  const rapidCount = telemetry?.rapidAccompanimentCount ?? 0;
  const hidActive = Boolean(telemetry?.globalHidActive);

  const handleKeyDown = (midi: number, e: React.PointerEvent) => {
    e.preventDefault();
    if (pointerHeldMidiRef.current !== null && pointerHeldMidiRef.current !== midi) {
      onDirectNote(pointerHeldMidiRef.current, 0, false);
    }
    pointerHeldMidiRef.current = midi;
    onDirectNote(midi, 94, true);
  };

  const handleKeyEnter = (midi: number, e: React.PointerEvent) => {
    if ((e.buttons & 1) === 0) return;
    if (pointerHeldMidiRef.current !== null && pointerHeldMidiRef.current !== midi) {
      onDirectNote(pointerHeldMidiRef.current, 0, false);
      pointerHeldMidiRef.current = midi;
      onDirectNote(midi, 90, true);
    }
  };

  const handleKeyUp = () => {
    if (pointerHeldMidiRef.current !== null) {
      onDirectNote(pointerHeldMidiRef.current, 0, false);
      pointerHeldMidiRef.current = null;
    }
  };

  return (
    <section
      className={`perf-strip ${collapsed ? 'perf-strip--collapsed' : ''}`}
      onPointerUp={handleKeyUp}
      onPointerLeave={handleKeyUp}
    >
      {/* Strip Telemetry Header & Collapse Handle */}
      <div className="perf-strip__head">
        <button
          type="button"
          className="btn btn--xs btn--ghost perf-strip__toggle"
          onClick={onToggleCollapse}
          title={collapsed ? t.performanceStrip.expand : t.performanceStrip.collapse}
        >
          {collapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          <span>{collapsed ? t.performanceStrip.expand : t.performanceStrip.collapse}</span>
        </button>

        <div className="perf-strip__chips">
          <span className="perf-chip">
            <strong>{sectionName}</strong>
            {activePiece ? ` · M${measureIdx + 1}/${activePiece.measures.length}` : ''}
          </span>
          <span className={`perf-chip perf-chip--chord ${chordBorrowed ? 'is-borrowed' : ''}`}>
            <strong>{chordSymbol}</strong>
            {romanNumeral ? ` (${romanNumeral})` : ''}
          </span>
          <span className={`perf-chip ${leftRowColor !== 0 ? 'perf-chip--accent' : ''}`}>
            {t.performanceStrip.rowColorLabel}: <strong>{rowColorText}</strong>
          </span>
          <span className={`perf-chip ${rightOctaveShift !== 0 ? 'perf-chip--accent' : ''}`}>
            {t.performanceStrip.octaveShiftLabel}: <strong>{octaveText}</strong>
          </span>
          <span className="perf-chip">
            {t.performanceStrip.rapidAccompLabel}: <strong>{rapidCount}</strong>
          </span>
          <span className={`perf-chip ${hidActive ? 'perf-chip--ok' : ''}`}>
            {t.performanceStrip.globalHidLabel}:{' '}
            <strong>
              {hidActive ? t.performanceStrip.globalHidOn : t.performanceStrip.globalHidOff}
            </strong>
          </span>
        </div>
      </div>

      {!collapsed && (
        <>
          {/* Live 88-Key Piano Mirror Strip */}
          <div className="piano88-strip" role="group" aria-label="88-Key Live Mirror">
            <div className="piano88-whites">
              {whiteKeys.map(({ midi }) => {
                const isActive = activeSet.has(midi);
                const hand = activeNoteHands.get(midi) ?? 'right';
                const isC = midi % 12 === 0;
                const oct = Math.floor(midi / 12) - 1;
                return (
                  <button
                    key={midi}
                    type="button"
                    className={`piano88-white ${isActive ? HAND_CSS_CLASSES[hand] : ''}`}
                    onPointerDown={(e) => handleKeyDown(midi, e)}
                    onPointerEnter={(e) => handleKeyEnter(midi, e)}
                    aria-label={`MIDI ${midi}`}
                  >
                    {isC && <span className="piano88-c-label">C{oct}</span>}
                  </button>
                );
              })}
            </div>

            {blackKeys.map(({ midi, leftPct }) => {
              const isActive = activeSet.has(midi);
              const hand = activeNoteHands.get(midi) ?? 'right';
              return (
                <button
                  key={midi}
                  type="button"
                  className={`piano88-black ${isActive ? HAND_CSS_CLASSES[hand] : ''}`}
                  style={{ left: `${leftPct}%` }}
                  onPointerDown={(e) => handleKeyDown(midi, e)}
                  onPointerEnter={(e) => handleKeyEnter(midi, e)}
                  aria-label={`MIDI ${midi}`}
                />
              );
            })}
          </div>

          {/* Live Deconstruction & Causal Note Bar */}
          <div className="perf-strip__causal">
            <div className="tension-meter" title={t.performanceStrip.tensionLabel}>
              <span className="tension-meter__label">
                {t.performanceStrip.tensionLabel} {Math.round(tension * 100)}%
              </span>
              <div className="tension-meter__track">
                <div
                  className={`tension-meter__fill ${chordBorrowed ? 'is-borrowed' : ''}`}
                  style={{ width: `${Math.round(tension * 100)}%` }}
                />
              </div>
            </div>
            <div className="perf-strip__note" title={causalNote}>
              {causalNote}
            </div>
          </div>
        </>
      )}
    </section>
  );
};
