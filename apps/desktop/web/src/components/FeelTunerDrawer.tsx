import React, { useEffect, useRef, useState } from 'react';
import {
  Circle,
  Download,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { unstrungApi, unstrungWs } from '../api/client';
import { useI18n } from '../i18n';
import { getInstrumentPalette } from '../scene/alien/InstrumentPalette';
import {
  ALL_BRANCHES,
  type ApiErrorPayload,
  type AudioEngineStatus,
  type AudioExportFormat,
  type BranchKind,
  type ConcertPiece,
  type ConductorConfig,
  type ConductorTelemetry,
  type InstrumentBlend,
  type InstrumentCategory,
  type KeyKind,
  type MeasureScore,
  type RecordAction,
  type TypingSubMode,
  type WeightSnapshotMeta,
} from '../types/protocol';
import { extractErrorMessage } from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

interface FeelTunerDrawerProps {
  config: ConductorConfig;
  channelGains: Record<number, number>;
  audioStatus: AudioEngineStatus | null;
  activeBranch: BranchKind;
  vampHold: boolean;
  telemetry: ConductorTelemetry | null;
  activePiece: ConcertPiece | null;
  showEnergyRibbons: boolean;
  recordedTakesCount: number;
  onUpdateConfig: (next: ConductorConfig) => void;
  onUpdateChannelGains: (next: Record<number, number>) => void;
  onSoloChannel: (channel: number) => void;
  onChangeBranch: (branch: BranchKind, vampHold: boolean) => void;
  onRecordAction: (action: RecordAction) => void;
  onMuteNow: () => void;
  onExportMidi: () => void;
  onExportJson: () => void;
  onImportRecordingJson: (file: File) => void;
  onExportUnstrungAct: () => void;
  onImportUnstrungAct: (file: File) => void;
  onToggleEnergyRibbons: () => void;
  onRepertoireChanged?: () => void;
  onOpenSettings: () => void;
}

const TYPING_SUB_MODES: TypingSubMode[] = [
  'score_follow',
  'semantic_variation',
  'llm_compose',
];

const FALLBACK_CHANNELS: Array<{
  channel: number;
  key: keyof Pick<InstrumentBlend, 'piano' | 'strings' | 'erhu' | 'guzheng' | 'clarinet'>;
  category: InstrumentCategory;
}> = [
  { channel: 0, key: 'piano', category: 'keyboard' },
  { channel: 1, key: 'strings', category: 'bowed_string' },
  { channel: 2, key: 'erhu', category: 'bowed_string' },
  { channel: 3, key: 'guzheng', category: 'plucked_string' },
  { channel: 4, key: 'clarinet', category: 'woodwind' },
];

function classifyCharKeyKind(key: string): KeyKind {
  if (key === ' ') return 'space';
  if (key === 'Enter') return 'enter';
  if (key === 'Backspace') return 'backspace';
  if (key === ',' || key === '，') return 'punct_comma';
  if (key === '.' || key === '。') return 'punct_period';
  if (key === '?' || key === '？') return 'punct_question';
  if (key === '!' || key === '！') return 'punct_exclaim';
  return 'char';
}

export const FeelTunerDrawer: React.FC<FeelTunerDrawerProps> = ({
  config,
  channelGains,
  audioStatus,
  activeBranch,
  vampHold,
  telemetry,
  activePiece,
  showEnergyRibbons,
  recordedTakesCount,
  onUpdateConfig,
  onUpdateChannelGains,
  onSoloChannel,
  onChangeBranch,
  onRecordAction,
  onMuteNow,
  onExportMidi,
  onExportJson,
  onImportRecordingJson,
  onExportUnstrungAct,
  onImportUnstrungAct,
  onToggleEnergyRibbons,
  onRepertoireChanged,
  onOpenSettings,
}) => {
  const { locale, t } = useI18n();
  const [typingText, setTypingText] = useState('');
  const [composing, setComposing] = useState(false);
  const [exportingRecordingFormat, setExportingRecordingFormat] =
    useState<AudioExportFormat | null>(null);
  const [exportingLlmAudio, setExportingLlmAudio] = useState(false);
  const [composedSession, setComposedSession] = useState<{
    pieceId: string;
    measures: MeasureScore[];
    moodLabel: string;
    model: string;
    promptText: string;
    savedPiece: ConcertPiece | null;
  } | null>(null);
  const typingKeyDownTimesRef = useRef<Map<string, number>>(new Map());

  const [profileId, setProfileId] = useState('default');
  const [profiles, setProfiles] = useState<string[]>(['default']);
  const [snapshots, setSnapshots] = useState<WeightSnapshotMeta[]>([]);
  const [marwBusy, setMarwBusy] = useState(false);
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  // Guided 20-second MARW calibration timer state
  const GUIDED_CALIBRATION_SEC = 20;
  const [calibRunning, setCalibRunning] = useState(false);
  const [calibElapsedSec, setCalibElapsedSec] = useState(0);
  const [calibSamples, setCalibSamples] = useState(0);
  const [calibDoneMsg, setCalibDoneMsg] = useState<string | null>(null);
  const calibStartedAtRef = useRef<number>(0);

  const importJsonRef = useRef<HTMLInputElement | null>(null);
  const importActRef = useRef<HTMLInputElement | null>(null);

  const loadProfiles = async () => {
    try {
      const res = await unstrungApi.listProfiles();
      setProfiles(res.profiles.length > 0 ? res.profiles : ['default']);
      if (res.activeProfileId) setProfileId(res.activeProfileId);
      setSnapshots(res.snapshots);
    } catch {
      // Backend might be offline at initial mount
    }
  };

  useEffect(() => {
    void loadProfiles();
  }, []);

  useEffect(() => {
    setComposedSession((prev) =>
      prev && activePiece?.id === prev.pieceId ? prev : null,
    );
  }, [activePiece?.id]);

  const patchPhrase = <K extends keyof ConductorConfig['phraseShaping']>(
    key: K,
    val: ConductorConfig['phraseShaping'][K],
  ) => {
    onUpdateConfig({
      ...config,
      phraseShaping: {
        ...config.phraseShaping,
        [key]: val,
      },
    });
  };

  const patchTop = <K extends keyof ConductorConfig>(key: K, val: ConductorConfig[K]) => {
    onUpdateConfig({ ...config, [key]: val });
  };

  const patchChannelGain = (channel: number, val: number) => {
    onUpdateChannelGains({ ...channelGains, [channel]: val });
  };

  const handleComposeText = async () => {
    if (!activePiece || !typingText.trim()) return;
    setComposing(true);
    setError(null);
    const cursor = telemetry?.measureIndex ?? 0;
    try {
      const result = await unstrungApi.composeFromText({
        pieceId: activePiece.id,
        text: typingText.trim(),
        homeTonicPc: activePiece.homeTonicPc,
        isMinorMode: activePiece.isMinorMode,
        baseBpm: activePiece.baseBpm,
        measureCount: 2,
        startingMeasureIndex: cursor,
        recentMeasures: activePiece.measures.slice(Math.max(0, cursor - 2), cursor + 1),
        cursorMeasure: cursor,
        locale,
      });
      unstrungWs.appendComposedMeasures({
        pieceId: activePiece.id,
        measures: result.measures,
        recommendedBranch: result.recommendedBranch,
        instrumentBlend: result.instrumentBlend,
        moodLabel: result.moodLabel,
      });
      setComposedSession((prev) => ({
        pieceId: activePiece.id,
        measures:
          prev && prev.pieceId === activePiece.id
            ? [...prev.measures, ...result.measures]
            : [...result.measures],
        moodLabel: result.moodLabel,
        model: result.model,
        promptText: typingText.trim(),
        savedPiece: null,
      }));
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setComposing(false);
    }
  };

  const handleExportRecordingAudio = async (format: AudioExportFormat) => {
    setExportingRecordingFormat(format);
    setError(null);
    try {
      await unstrungApi.downloadRecordingAudio(format);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setExportingRecordingFormat(null);
    }
  };

  const handleExportLlmAudio = async () => {
    if (!activePiece || !composedSession || composedSession.measures.length === 0) return;
    setExportingLlmAudio(true);
    setError(null);
    try {
      const saved = await unstrungApi.exportComposedSnippetAudio({
        activePiece,
        measures: composedSession.measures,
        moodLabel: composedSession.moodLabel,
        model: composedSession.model,
        promptText: composedSession.promptText,
        locale,
        cachedPiece: composedSession.savedPiece,
        format: 'm4a',
      });
      setComposedSession((prev) => (prev ? { ...prev, savedPiece: saved } : prev));
      onRepertoireChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setExportingLlmAudio(false);
    }
  };

  const handleCalibrate = async (fromGuided = false) => {
    setMarwBusy(true);
    setError(null);
    setCalibDoneMsg(null);
    try {
      await unstrungApi.calibrateProfile({ profileId, pieceId: activePiece?.id });
      await loadProfiles();
      if (fromGuided) {
        setCalibDoneMsg(t.feel.marwGuidedDone);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setMarwBusy(false);
    }
  };

  useEffect(() => {
    if (!calibRunning) return;
    if (telemetry?.zeroGateOpen || (telemetry?.activeMidiNotes.length ?? 0) > 0) {
      setCalibSamples((prev) => prev + 1);
    }
  }, [calibRunning, telemetry]);

  useEffect(() => {
    if (!calibRunning) return;
    calibStartedAtRef.current = performance.now();
    const timer = window.setInterval(() => {
      const elapsed = (performance.now() - calibStartedAtRef.current) / 1000;
      if (elapsed >= GUIDED_CALIBRATION_SEC) {
        window.clearInterval(timer);
        setCalibElapsedSec(GUIDED_CALIBRATION_SEC);
        setCalibRunning(false);
        void handleCalibrate(true);
      } else {
        setCalibElapsedSec(elapsed);
      }
    }, 100);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [calibRunning]);

  const startGuidedCalibration = () => {
    setError(null);
    setCalibDoneMsg(null);
    setCalibElapsedSec(0);
    setCalibSamples(0);
    setCalibRunning(true);
  };

  const handleDpo = async () => {
    if (recordedTakesCount < 2) {
      setError({
        code: 'INSUFFICIENT_PREFERENCE_DATA',
        message: t.feel.marwDpoNeedTakes,
      });
      return;
    }
    setMarwBusy(true);
    setError(null);
    try {
      await unstrungApi.dpoUpdateProfile({ profileId });
      await loadProfiles();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setMarwBusy(false);
    }
  };

  const handleRollback = async (version: number) => {
    setMarwBusy(true);
    setError(null);
    try {
      await unstrungApi.rollbackProfile(profileId, version);
      await loadProfiles();
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setMarwBusy(false);
    }
  };

  const residual = telemetry?.residual ?? [0, 0, 0, 0, 0, 0, 0, 0];
  const ps = config.phraseShaping;
  const isRecording = telemetry?.isRecording ?? false;

  const mixerChannels =
    audioStatus && audioStatus.soundbanks.length > 0
      ? audioStatus.soundbanks.map((sb) => ({
          channel: sb.channel,
          label: sb.name || sb.instrument,
          category: sb.category ?? 'keyboard',
          loaded: sb.loaded,
        }))
      : FALLBACK_CHANNELS.map((f) => ({
          channel: f.channel,
          label: t.feel.instruments[f.key],
          category: f.category,
          loaded: true,
        }));

  return (
    <div className="drawer-content">
      {error && <ApiErrorAlert error={error} onOpenSettings={onOpenSettings} />}

      {/* 1. Dynamic N-Channel Instrument Mixer */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.mixerTitle}</h4>
          <button
            type="button"
            className="btn btn--xs"
            onClick={() => onSoloChannel(mixerChannels[0]?.channel ?? 0)}
          >
            {t.feel.mixerResetAll}
          </button>
        </div>

        <div className="slider-list">
          {mixerChannels.map((ch) => {
            const val = channelGains[ch.channel] ?? 0;
            const palette = getInstrumentPalette(ch.category);
            return (
              <div key={`${ch.channel}-${ch.label}`} className="mixer-row">
                <div className="mixer-row__head">
                  <span className="mixer-row__title">
                    <span
                      className="inst-pill__dot"
                      style={{ backgroundColor: palette.primaryCss }}
                    />
                    <span>
                      Ch{ch.channel} · {ch.label}
                    </span>
                    <span className="badge badge--subtle">{t.categories[ch.category]}</span>
                    {!ch.loaded && (
                      <span className="badge badge--error">ERR</span>
                    )}
                  </span>
                  <div className="action-row">
                    <span className="slider-row__val">{Math.round(val * 100)}%</span>
                    <button
                      type="button"
                      className={`btn btn--xs ${val > 0.02 ? 'btn--accent-outline' : ''}`}
                      onClick={() => onSoloChannel(ch.channel)}
                    >
                      {t.feel.mixerSolo}
                    </button>
                  </div>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.02}
                  value={val}
                  onChange={(e) => patchChannelGain(ch.channel, Number(e.target.value))}
                />
              </div>
            );
          })}
        </div>
      </section>

      {/* 2. Phrase, Kinematics & Broadcast Feel Parameters */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.phraseParamsTitle}</h4>
        </div>

        <div className="toggle-list">
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.rapidTapToAccompaniment}
              onChange={(e) => patchTop('rapidTapToAccompaniment', e.target.checked)}
            />
            <span>{t.feel.rapidTapToAccompaniment}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.rowChordColorShift}
              onChange={(e) => patchTop('rowChordColorShift', e.target.checked)}
            />
            <span>{t.feel.rowChordColorShift}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.rightHandOctaveDrift}
              onChange={(e) => patchTop('rightHandOctaveDrift', e.target.checked)}
            />
            <span>{t.feel.rightHandOctaveDrift}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.globalKeyboardCapture}
              onChange={(e) => patchTop('globalKeyboardCapture', e.target.checked)}
            />
            <span>{t.feel.globalKeyboardCapture}</span>
            {config.globalKeyboardCapture && (
              <span
                className={`badge ${
                  telemetry?.globalHidActive ? 'badge--ok' : 'badge--warn'
                }`}
              >
                {telemetry?.globalHidActive
                  ? t.feel.globalHidActiveBadge
                  : t.feel.globalHidPermissionHint}
              </span>
            )}
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.zeroInputHardGate}
              onChange={(e) => patchTop('zeroInputHardGate', e.target.checked)}
            />
            <span>{t.feel.zeroInputHardGate}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.micBreathEnabled}
              onChange={(e) => patchTop('micBreathEnabled', e.target.checked)}
            />
            <span>{t.feel.micBreathEnabled}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={config.mouseBatonEnabled}
              onChange={(e) => patchTop('mouseBatonEnabled', e.target.checked)}
            />
            <span>{t.feel.mouseBatonEnabled}</span>
          </label>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={showEnergyRibbons}
              onChange={onToggleEnergyRibbons}
            />
            <span>{t.topbar.ribbonsToggle}</span>
          </label>
        </div>

        <div className="slider-list">
          <SliderRow
            label={t.feel.broadcastDelayMs}
            value={config.broadcastDelayMs}
            min={0}
            max={600}
            step={10}
            display={`${Math.round(config.broadcastDelayMs)} ms`}
            onChange={(v) => patchTop('broadcastDelayMs', v)}
          />
          <SliderRow
            label={t.feel.minStepGuardMs}
            value={ps.minStepGuardMs}
            min={20}
            max={220}
            step={5}
            display={`${Math.round(ps.minStepGuardMs)} ms`}
            onChange={(v) => patchPhrase('minStepGuardMs', v)}
          />
          <SliderRow
            label={t.feel.elasticQuantizeStrength}
            value={ps.elasticQuantizeStrength}
            min={0}
            max={1}
            step={0.02}
            display={ps.elasticQuantizeStrength.toFixed(2)}
            onChange={(v) => patchPhrase('elasticQuantizeStrength', v)}
          />
          <SliderRow
            label={t.feel.phraseArcDepth}
            value={ps.phraseArcDepth}
            min={0}
            max={1}
            step={0.02}
            display={ps.phraseArcDepth.toFixed(2)}
            onChange={(v) => patchPhrase('phraseArcDepth', v)}
          />
          <SliderRow
            label={t.feel.melodyLift}
            value={ps.melodyLift}
            min={0}
            max={1}
            step={0.02}
            display={ps.melodyLift.toFixed(2)}
            onChange={(v) => patchPhrase('melodyLift', v)}
          />
          <SliderRow
            label={t.feel.velocityMin}
            value={ps.velocityMin}
            min={10}
            max={100}
            step={1}
            display={`${ps.velocityMin}`}
            onChange={(v) => patchPhrase('velocityMin', Math.min(v, ps.velocityMax - 4))}
          />
          <SliderRow
            label={t.feel.velocityMax}
            value={ps.velocityMax}
            min={40}
            max={127}
            step={1}
            display={`${ps.velocityMax}`}
            onChange={(v) => patchPhrase('velocityMax', Math.max(v, ps.velocityMin + 4))}
          />
          <SliderRow
            label={t.feel.phraseFlowBeats}
            value={ps.phraseFlowBeatsPerTrigger}
            min={0.25}
            max={4}
            step={0.25}
            display={ps.phraseFlowBeatsPerTrigger.toFixed(2)}
            onChange={(v) => patchPhrase('phraseFlowBeatsPerTrigger', v)}
          />
          <SliderRow
            label={t.feel.typingSustainHoldSec}
            value={config.typingSustainHoldSec}
            min={0.2}
            max={5}
            step={0.1}
            display={`${config.typingSustainHoldSec.toFixed(1)} s`}
            onChange={(v) => patchTop('typingSustainHoldSec', v)}
          />
          <SliderRow
            label={t.feel.typingFadeOutSec}
            value={config.typingFadeOutSec}
            min={0.2}
            max={6}
            step={0.1}
            display={`${config.typingFadeOutSec.toFixed(1)} s`}
            onChange={(v) => patchTop('typingFadeOutSec', v)}
          />
          <SliderRow
            label={t.feel.antiMispressMs}
            value={config.antiMispressMs}
            min={0}
            max={40}
            step={1}
            display={`${Math.round(config.antiMispressMs)} ms`}
            onChange={(v) => patchTop('antiMispressMs', v)}
          />
          <SliderRow
            label={t.feel.antiMispressMm}
            value={config.antiMispressMm}
            min={0}
            max={45}
            step={1}
            display={`${Math.round(config.antiMispressMm)} mm`}
            onChange={(v) => patchTop('antiMispressMm', v)}
          />
        </div>
      </section>

      {/* 3. Recording & 4-Layer .unstrung-act / .mid / .json I/O */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.recordingTitle}</h4>
        </div>
        <div className="action-row">
          {!isRecording ? (
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => onRecordAction('start')}
            >
              <Circle size={11} className="text-danger" />
              <span>{t.topbar.record}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--xs btn--danger"
              onClick={() => onRecordAction('stop')}
            >
              <Square size={11} />
              <span>{t.topbar.stopRecord}</span>
            </button>
          )}
          <button type="button" className="btn btn--xs" onClick={() => onRecordAction('replay')}>
            <Play size={11} />
            <span>{t.topbar.replay}</span>
          </button>
          <button type="button" className="btn btn--xs" onClick={() => onRecordAction('clear')}>
            <Trash2 size={11} />
            <span>{t.topbar.clearRecord}</span>
          </button>
        </div>

        <div className="action-row">
          <button
            type="button"
            className="btn btn--xs btn--accent"
            disabled={exportingRecordingFormat !== null}
            onClick={() => void handleExportRecordingAudio('m4a')}
            title={t.feel.exportRecordingTooltip}
          >
            {exportingRecordingFormat === 'm4a' ? (
              <Loader2 size={11} className="spin" />
            ) : (
              <Download size={11} />
            )}
            <span>
              {exportingRecordingFormat === 'm4a'
                ? t.common.renderingAudio
                : t.feel.exportRecordingM4a}
            </span>
          </button>
          <button
            type="button"
            className="btn btn--xs"
            disabled={exportingRecordingFormat !== null}
            onClick={() => void handleExportRecordingAudio('wav')}
            title={t.feel.exportRecordingTooltip}
          >
            {exportingRecordingFormat === 'wav' ? (
              <Loader2 size={11} className="spin" />
            ) : (
              <Download size={11} />
            )}
            <span>
              {exportingRecordingFormat === 'wav'
                ? t.common.renderingAudio
                : t.feel.exportRecordingWav}
            </span>
          </button>
          <button type="button" className="btn btn--xs" onClick={onExportUnstrungAct}>
            <Download size={11} />
            <span>{t.topbar.exportUnstrungAct}</span>
          </button>
          <button
            type="button"
            className="btn btn--xs"
            onClick={() => importActRef.current?.click()}
          >
            <Upload size={11} />
            <span>{t.topbar.importUnstrungAct}</span>
          </button>
          <button type="button" className="btn btn--xs" onClick={onExportMidi}>
            <Download size={11} />
            <span>{t.topbar.exportMidi}</span>
          </button>
          <button type="button" className="btn btn--xs" onClick={onExportJson}>
            <Download size={11} />
            <span>{t.topbar.exportJson}</span>
          </button>
          <button
            type="button"
            className="btn btn--xs"
            onClick={() => importJsonRef.current?.click()}
          >
            <Upload size={11} />
            <span>{t.topbar.importJson}</span>
          </button>
          <input
            ref={importActRef}
            type="file"
            accept=".unstrung-act,.unstrung-act.json,.json"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onImportUnstrungAct(file);
              e.target.value = '';
            }}
          />
          <input
            ref={importJsonRef}
            type="file"
            accept=".json,.unstrung-action.json"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onImportRecordingJson(file);
              e.target.value = '';
            }}
          />
        </div>
      </section>

      {/* 4. 7-Branch Selector + Vamp Hold */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.branchTitle}</h4>
          <label className="checkbox-pill">
            <input
              type="checkbox"
              checked={vampHold}
              onChange={(e) => onChangeBranch(activeBranch, e.target.checked)}
            />
            <span>{t.feel.vampHold}</span>
          </label>
        </div>
        <div className="branch-grid">
          {ALL_BRANCHES.map((branch) => (
            <button
              key={branch}
              type="button"
              className={`btn btn--xs ${activeBranch === branch ? 'btn--accent' : ''}`}
              onClick={() => onChangeBranch(branch, vampHold)}
            >
              {t.branches[branch]}
            </button>
          ))}
        </div>
      </section>

      {/* 5. Typing-to-Music Studio */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.typingTitle}</h4>
          <select
            className="select select--xs"
            value={config.typingSubMode}
            onChange={(e) => patchTop('typingSubMode', e.target.value as TypingSubMode)}
          >
            {TYPING_SUB_MODES.map((sm) => (
              <option key={sm} value={sm}>
                {t.typingSubModes[sm]}
              </option>
            ))}
          </select>
        </div>

        <textarea
          data-unstrung-typing="true"
          className="textarea"
          rows={3}
          placeholder={t.feel.typingInputPlaceholder}
          value={typingText}
          onChange={(e) => setTypingText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              e.preventDefault();
              e.stopPropagation();
              onMuteNow();
              return;
            }
            if (e.repeat) return;
            const code = e.code || e.key;
            const now = performance.now();
            typingKeyDownTimesRef.current.set(code, now);
            unstrungWs.sendRawKey({
              action: 'down',
              code,
              timestampMs: now,
              keyKind: classifyCharKeyKind(e.key),
              dwellMs: 0,
            });
          }}
          onKeyUp={(e) => {
            if (e.key === 'Escape') return;
            const code = e.code || e.key;
            const now = performance.now();
            const downAt = typingKeyDownTimesRef.current.get(code);
            typingKeyDownTimesRef.current.delete(code);
            const dwellMs = downAt !== undefined ? Math.max(1, now - downAt) : 1;
            unstrungWs.sendRawKey({
              action: 'up',
              code,
              timestampMs: now,
              keyKind: classifyCharKeyKind(e.key),
              dwellMs,
            });
          }}
        />

        <div className="action-row">
          <button
            type="button"
            className="btn btn--sm btn--accent"
            disabled={!activePiece || !typingText.trim() || composing}
            onClick={() => void handleComposeText()}
          >
            <Sparkles size={12} />
            <span>{composing ? t.common.loading : t.feel.typingSendCompose}</span>
          </button>
          {composedSession && activePiece && (
            <button
              type="button"
              className="btn btn--sm btn--accent-outline"
              disabled={exportingLlmAudio}
              onClick={() => void handleExportLlmAudio()}
            >
              {exportingLlmAudio ? (
                <Loader2 size={12} className="spin" />
              ) : (
                <Download size={12} />
              )}
              <span>
                {exportingLlmAudio ? t.common.renderingAudio : t.feel.saveLlmAudioForFriends}
              </span>
            </button>
          )}
          {composedSession && (
            <span className="badge badge--ok">
              +{composedSession.measures.length} {t.repertoire.measuresUnit}
              {composedSession.moodLabel ? ` · ${composedSession.moodLabel}` : ''}
            </span>
          )}
        </div>

        {telemetry && (
          <div className="stat-grid">
            <div className="stat-box">
              <span className="stat-box__label">{t.feel.typingWpm}</span>
              <strong>{Math.round(telemetry.typing.wpm)}</strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.feel.typingPhase}</span>
              <strong>{telemetry.typing.pausePhase || '--'}</strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.feel.typingSteps}</span>
              <strong>
                {telemetry.typing.stepIndex}/{telemetry.typing.totalSteps}
              </strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.feel.typingAutoBranch}</span>
              <strong>{t.branches[telemetry.typing.autoBranch]}</strong>
            </div>
          </div>
        )}
      </section>

      {/* 6. Personal MARW Calibration & 30-Snapshot Rollback */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.feel.marwTitle}</h4>
          <button type="button" className="btn btn--xs" onClick={() => void loadProfiles()}>
            <RefreshCw size={11} />
          </button>
        </div>

        <div className="action-row">
          <label className="control-label">{t.feel.marwProfileLabel}</label>
          <select
            className="select select--xs"
            value={profileId}
            onChange={(e) => setProfileId(e.target.value)}
          >
            {profiles.map((pid) => (
              <option key={pid} value={pid}>
                {pid}
              </option>
            ))}
          </select>
          {!calibRunning ? (
            <button
              type="button"
              className="btn btn--xs btn--accent"
              disabled={marwBusy}
              onClick={startGuidedCalibration}
            >
              {t.feel.marwGuidedBtn}
            </button>
          ) : (
            <>
              <button
                type="button"
                className="btn btn--xs btn--accent"
                disabled={marwBusy || calibElapsedSec < 4 || calibSamples === 0}
                onClick={() => {
                  setCalibRunning(false);
                  void handleCalibrate(true);
                }}
              >
                {t.feel.marwGuidedSubmitEarlyBtn}
              </button>
              <button
                type="button"
                className="btn btn--xs"
                onClick={() => setCalibRunning(false)}
              >
                {t.feel.marwGuidedStopBtn}
              </button>
            </>
          )}
          <button
            type="button"
            className="btn btn--xs"
            disabled={marwBusy || calibRunning}
            onClick={() => void handleCalibrate(false)}
          >
            {t.feel.marwCalibrateBtn}
          </button>
          <button
            type="button"
            className="btn btn--xs"
            disabled={marwBusy || recordedTakesCount < 2}
            title={recordedTakesCount < 2 ? t.feel.marwDpoNeedTakes : undefined}
            onClick={() => void handleDpo()}
          >
            {t.feel.marwDpoBtn}
          </button>
        </div>

        <div className="action-row">
          <span className={`badge ${recordedTakesCount >= 2 ? 'badge--ok' : 'badge--subtle'}`}>
            {t.feel.marwDpoTakesBadge}: {recordedTakesCount}/2
          </span>
          {recordedTakesCount < 2 && (
            <span className="muted-inline">{t.feel.marwDpoNeedTakes}</span>
          )}
        </div>

        {calibRunning && (
          <div className="panel-subcard marw-guided-card">
            <div className="slider-row__head">
              <strong>{t.feel.marwGuidedProgress}</strong>
              <span className="slider-row__val">
                {Math.max(0, GUIDED_CALIBRATION_SEC - calibElapsedSec).toFixed(1)}s · {calibSamples} samples
              </span>
            </div>
            <div className="progress-track">
              <div
                className="progress-track__fill"
                style={{
                  width: `${Math.min(100, (calibElapsedSec / GUIDED_CALIBRATION_SEC) * 100)}%`,
                }}
              />
            </div>
            <div className="muted-note">{t.feel.marwGuidedPrompt}</div>
          </div>
        )}

        {calibDoneMsg && (
          <div className="banner banner--ok">
            <span>{calibDoneMsg}</span>
          </div>
        )}

        <div className="muted-inline">{t.feel.marwResidualTitle}</div>
        <div className="residual-bars">
          {residual.slice(0, 8).map((val, idx) => {
            const clamped = Math.max(-1, Math.min(1, val));
            const widthPct = Math.abs(clamped) * 50;
            const leftPct = clamped >= 0 ? 50 : 50 - widthPct;
            return (
              <div key={idx} className="residual-row">
                <span className="residual-row__idx">r{idx}</span>
                <div className="residual-row__track">
                  <div className="residual-row__center" />
                  <div
                    className="residual-row__fill"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                </div>
                <span className="residual-row__val">{val.toFixed(2)}</span>
              </div>
            );
          })}
        </div>

        <div className="muted-inline">{t.feel.marwSnapshotsTitle}</div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t.feel.marwVersionCol}</th>
                <th>{t.feel.marwLossCol}</th>
                <th>{t.feel.marwTrainSecCol}</th>
                <th>{t.feel.marwStatusCol}</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {snapshots
                .filter((s) => s.profileId === profileId)
                .map((snap) => (
                  <tr key={`${snap.profileId}-${snap.version}`}>
                    <td>
                      v{snap.version} {snap.isActive ? `(${t.common.active})` : ''}
                    </td>
                    <td>{snap.loss.toFixed(4)}</td>
                    <td>{snap.trainSec.toFixed(1)}s</td>
                    <td>
                      {snap.validatorPassed
                        ? t.feel.marwValidatorPassed
                        : t.feel.marwValidatorFailed}
                    </td>
                    <td>
                      {!snap.isActive && (
                        <button
                          type="button"
                          className="btn btn--xs"
                          disabled={marwBusy}
                          onClick={() => void handleRollback(snap.version)}
                        >
                          <RotateCcw size={11} />
                          <span>{t.feel.marwRollbackBtn}</span>
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  display: string;
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  value,
  min,
  max,
  step,
  display,
  onChange,
}) => (
  <label className="slider-row">
    <div className="slider-row__head">
      <span>{label}</span>
      <span className="slider-row__val">{display}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    />
  </label>
);
