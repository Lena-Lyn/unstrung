import React from 'react';
import {
  BookOpen,
  Circle,
  Cpu,
  FileMusic,
  Languages,
  Maximize2,
  Mic,
  Minimize2,
  Pause,
  Piano,
  Play,
  Plus,
  RotateCcw,
  Settings,
  Sliders,
  Square,
  Waves,
} from 'lucide-react';
import { useI18n } from '../i18n';
import type { WsConnectionState } from '../api/client';
import { getInstrumentPalette } from '../scene/alien/InstrumentPalette';
import type { BackdropPreset, CameraPreset, StageViewMode } from '../scene/StageTypes';
import type {
  AudioEngineStatus,
  ConcertPiece,
  ConductorConfig,
  ConductorTelemetry,
  ControlMode,
  PieceSummary,
  RecordAction,
  StepAdvancementMode,
  TransportAction,
} from '../types/protocol';

export type DrawerId =
  | 'repertoire'
  | 'humming'
  | 'lab'
  | 'feel'
  | 'settings'
  | 'wiki';

interface TopControlBarProps {
  pieces: PieceSummary[];
  activePiece: ConcertPiece | null;
  telemetry: ConductorTelemetry | null;
  conductorConfig: ConductorConfig;
  channelGains: Record<number, number>;
  wsState: WsConnectionState;
  wsLatencyMs: number | null;
  audioStatus: AudioEngineStatus | null;
  llmConfigured: boolean;
  gpuWorkerConfigured: boolean;
  s1Status: 'rules' | 'llm' | 'err';
  s1ErrorDetail?: string;
  viewMode: StageViewMode;
  cameraPreset: CameraPreset;
  backdropPreset: BackdropPreset;
  activeDrawer: DrawerId | null;
  onSelectPiece: (pieceId: string) => void;
  onTransport: (action: TransportAction, measureIndex?: number) => void;
  onChangeMode: (mode: ControlMode) => void;
  onChangeAdvancement: (advancement: StepAdvancementMode) => void;
  onRecordAction: (action: RecordAction) => void;
  onSoloChannel: (channel: number) => void;
  onToggleLayerChannel: (channel: number) => void;
  onChangeViewMode: (mode: StageViewMode) => void;
  onChangeCameraPreset: (preset: CameraPreset) => void;
  onChangeBackdropPreset: (preset: BackdropPreset) => void;
  onEnterStageMode: () => void;
  onCloseLid: () => void;
  onToggleDrawer: (drawer: DrawerId) => void;
}

const CONTROL_MODES: ControlMode[] = [
  'free_conductor',
  'typing_music',
  'direct_play',
  'showcase_replay',
];

export const TopControlBar: React.FC<TopControlBarProps> = ({
  pieces,
  activePiece,
  telemetry,
  conductorConfig,
  channelGains,
  wsState,
  wsLatencyMs,
  audioStatus,
  llmConfigured,
  gpuWorkerConfigured,
  s1Status,
  s1ErrorDetail,
  viewMode,
  cameraPreset,
  backdropPreset,
  activeDrawer,
  onSelectPiece,
  onTransport,
  onChangeMode,
  onChangeAdvancement,
  onRecordAction,
  onSoloChannel,
  onToggleLayerChannel,
  onChangeViewMode,
  onChangeCameraPreset,
  onChangeBackdropPreset,
  onEnterStageMode,
  onCloseLid,
  onToggleDrawer,
}) => {
  const { locale, setLocale, t } = useI18n();

  const selectedPieceId = activePiece?.id ?? telemetry?.pieceId ?? '';
  const measureCurrent = (telemetry?.measureIndex ?? 0) + 1;
  const measureTotal = telemetry?.totalMeasures ?? activePiece?.measures.length ?? 0;
  const currentBpm = telemetry?.currentBpm ?? activePiece?.baseBpm ?? 0;
  const isRecording = telemetry?.isRecording ?? false;
  const isPlaying =
    telemetry?.mode === 'showcase_replay' || telemetry?.zeroGateOpen || telemetry?.isReplaying;

  const wsLabel =
    wsState === 'connected'
      ? t.topbar.wsConnected
      : wsState === 'connecting'
        ? t.topbar.wsConnecting
        : wsState === 'reconnecting'
          ? t.topbar.wsReconnecting
          : t.topbar.wsDisconnected;

  const soundbanks = audioStatus?.soundbanks ?? [];

  return (
    <header className="topbar">
      {/* Row 1: Brand, 1-Click Piece Switcher, Transport, Mode & Step, Compact Health */}
      <div className="topbar__row topbar__row--primary">
        <div className="topbar__brand">
          <span className="brand-mark">UNSTRUNG</span>
          <span className="brand-ver">v4.3</span>
        </div>

        <div className="piece-switcher">
          <select
            className="select select--xs piece-select"
            aria-label={t.topbar.pieceSelectLabel}
            value={selectedPieceId}
            onChange={(e) => {
              if (e.target.value) onSelectPiece(e.target.value);
            }}
          >
            {pieces.length === 0 && (
              <option value={selectedPieceId}>
                {activePiece
                  ? locale === 'en-US' && activePiece.titleEn
                    ? activePiece.titleEn
                    : activePiece.title
                  : t.app.noPieceSelected}
              </option>
            )}
            {pieces.map((p) => {
              const title = locale === 'en-US' && p.titleEn ? p.titleEn : p.title;
              return (
                <option key={p.id} value={p.id}>
                  {title}
                </option>
              );
            })}
            {selectedPieceId &&
              pieces.length > 0 &&
              !pieces.some((p) => p.id === selectedPieceId) && (
                <option value={selectedPieceId}>
                  {activePiece
                    ? locale === 'en-US' && activePiece.titleEn
                      ? activePiece.titleEn
                      : activePiece.title
                    : selectedPieceId}
                </option>
              )}
          </select>
          <span className="piece-meta-chip">
            M{measureTotal > 0 ? `${measureCurrent}/${measureTotal}` : '0/0'} ·{' '}
            {Math.round(currentBpm)}
          </span>
        </div>

        <div className="control-group control-group--nowrap">
          <button
            type="button"
            className={`btn btn--xs ${isPlaying ? 'btn--accent' : ''}`}
            onClick={() => onTransport('play')}
            title={t.topbar.play}
          >
            <Play size={12} />
            <span>{t.topbar.play}</span>
          </button>
          <button
            type="button"
            className="btn btn--xs"
            onClick={() => onTransport('pause')}
            title={t.topbar.pause}
          >
            <Pause size={12} />
            <span>{t.topbar.pause}</span>
          </button>
          <button
            type="button"
            className="btn btn--xs"
            onClick={() => onTransport('reset')}
            title={t.topbar.reset}
          >
            <RotateCcw size={12} />
          </button>
          {!isRecording ? (
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => onRecordAction('start')}
              title={t.topbar.record}
            >
              <Circle size={11} className="text-danger" />
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--xs btn--danger"
              onClick={() => onRecordAction('stop')}
              title={t.topbar.stopRecord}
            >
              <Square size={11} />
            </button>
          )}
        </div>

        <select
          className="select select--xs mode-select"
          aria-label={t.topbar.modeLabel}
          value={conductorConfig.mode}
          title={t.modeTooltips[conductorConfig.mode]}
          onChange={(e) => onChangeMode(e.target.value as ControlMode)}
        >
          {CONTROL_MODES.map((m) => (
            <option key={m} value={m}>
              {t.modes[m]}
            </option>
          ))}
        </select>

        <div className="segmented" title={t.advancementTooltips[conductorConfig.advancement]}>
          <button
            type="button"
            className={`segmented__btn ${
              conductorConfig.advancement === 'phrase_flow' ? 'is-active' : ''
            }`}
            onClick={() => onChangeAdvancement('phrase_flow')}
          >
            {t.advancements.phrase_flow}
          </button>
          <button
            type="button"
            className={`segmented__btn ${
              conductorConfig.advancement === 'elastic_step' ? 'is-active' : ''
            }`}
            onClick={() => onChangeAdvancement('elastic_step')}
          >
            {t.advancements.elastic_step}
          </button>
        </div>

        {/* Compact Health Telemetry Strip */}
        <div className="health-strip">
          <span className={`status-dot status-dot--${wsState}`} title={wsLabel}>
            {wsState === 'connected' ? 'WS' : wsLabel}
            {wsLatencyMs !== null ? ` ${wsLatencyMs}${t.common.msShort}` : ''}
          </span>
          <span className="health-chip" title={t.topbar.voices}>
            V:{Math.max(audioStatus?.activeVoices ?? 0, telemetry?.activeMidiNotes.length ?? 0)}
          </span>
          <span className="health-chip">
            {telemetry ? `${telemetry.inferenceLatencyUs.toFixed(0)}${t.common.usShort}` : '--'}
          </span>
          <span
            className={`health-chip ${telemetry?.zeroGateOpen ? 'health-chip--on' : ''}`}
            title={telemetry?.zeroGateOpen ? t.topbar.gateOpen : t.topbar.gateClosed}
          >
            {telemetry?.zeroGateOpen ? t.topbar.gateOpen : t.topbar.gateClosed}
          </span>
          <span className={`health-chip ${llmConfigured ? 'health-chip--ok' : 'health-chip--muted'}`}>
            {t.topbar.llmLabel}:{llmConfigured ? 'OK' : '--'}
          </span>
          <span
            className={`health-chip ${
              !llmConfigured
                ? 'health-chip--muted'
                : s1Status === 'err'
                  ? 'health-chip--warn'
                  : s1Status === 'llm'
                    ? 'health-chip--s1'
                    : 'health-chip--muted'
            }`}
            title={
              llmConfigured && s1Status === 'err'
                ? `${t.topbar.s1ErrTooltip}${s1ErrorDetail ? ` (${s1ErrorDetail})` : ''}`
                : t.topbar.s1Tooltip
            }
          >
            {!llmConfigured
              ? t.topbar.s1Rules
              : s1Status === 'err'
                ? t.topbar.s1Err
                : s1Status === 'llm'
                  ? t.topbar.s1Llm
                  : t.topbar.s1Rules}
          </span>
          <span
            className={`health-chip ${
              gpuWorkerConfigured ? 'health-chip--ok' : 'health-chip--muted'
            }`}
          >
            {t.topbar.gpuLabel}:{gpuWorkerConfigured ? 'OK' : '--'}
          </span>
          <button
            type="button"
            className="btn btn--xs btn--ghost"
            onClick={() => setLocale(locale === 'zh-CN' ? 'en-US' : 'zh-CN')}
            title="ZH / EN"
          >
            <Languages size={12} />
            <span>{locale === 'zh-CN' ? 'ZH' : 'EN'}</span>
          </button>
          <button
            type="button"
            className="btn btn--xs btn--accent-outline"
            onClick={onCloseLid}
            title={t.topbar.closeLidHint}
          >
            <Minimize2 size={11} />
            <span>{t.topbar.closeLid}</span>
          </button>
        </div>
      </div>

      {/* Row 2: Dynamic N-Instrument Quick-Switch Strip + Stage Toggle + 4K + Compact Drawers */}
      <div className="topbar__row topbar__row--secondary">
        <div className="inst-strip" title={t.topbar.instrumentStripHint}>
          {soundbanks.length === 0 ? (
            <span className="inst-strip__empty">{t.topbar.noInstrumentsLoaded}</span>
          ) : (
            soundbanks.map((sb) => {
              const gain = channelGains[sb.channel] ?? 0;
              const isActive = gain > 0.02;
              const palette = getInstrumentPalette(sb.category);
              const displayName = sb.name || sb.instrument;
              return (
                <div
                  key={`${sb.channel}-${sb.instrument}`}
                  className={`inst-pill ${isActive ? 'is-active' : ''} ${
                    !sb.loaded ? 'is-error' : ''
                  }`}
                  style={
                    isActive
                      ? ({ '--inst-color': palette.primaryCss } as React.CSSProperties)
                      : undefined
                  }
                >
                  <button
                    type="button"
                    className="inst-pill__main"
                    onClick={(e) => {
                      if (e.ctrlKey || e.shiftKey || e.metaKey) {
                        onToggleLayerChannel(sb.channel);
                      } else {
                        onSoloChannel(sb.channel);
                      }
                    }}
                    title={`${displayName} (Ch ${sb.channel} · ${t.categories[sb.category ?? 'keyboard']}) — ${t.topbar.instrumentStripHint}`}
                  >
                    <span
                      className="inst-pill__dot"
                      style={{ backgroundColor: palette.primaryCss }}
                    />
                    <span className="inst-pill__name">{displayName}</span>
                  </button>
                  <button
                    type="button"
                    className={`inst-pill__layer ${isActive ? 'is-active' : ''}`}
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleLayerChannel(sb.channel);
                    }}
                    title="+"
                    aria-label={`Layer ${displayName}`}
                  >
                    <Plus size={10} />
                  </button>
                </div>
              );
            })
          )}
        </div>

        <div className="topbar__right-controls">
          <div className="segmented">
            <button
              type="button"
              className={`segmented__btn ${viewMode === 'alien' ? 'is-active' : ''}`}
              onClick={() => onChangeViewMode('alien')}
            >
              <Cpu size={11} />
              <span>{t.topbar.viewAlien}</span>
            </button>
            <button
              type="button"
              className={`segmented__btn ${viewMode === 'piano' ? 'is-active' : ''}`}
              onClick={() => onChangeViewMode('piano')}
            >
              <Piano size={11} />
              <span>{t.topbar.viewPiano}</span>
            </button>
          </div>

          <select
            className="select select--xs compact-select"
            value={cameraPreset}
            aria-label={t.topbar.cameraLabel}
            onChange={(e) => onChangeCameraPreset(e.target.value as CameraPreset)}
          >
            <option value="concert_3q">{t.cameras.concert_3q}</option>
            <option value="overhead_88">{t.cameras.overhead_88}</option>
            <option value="hands_closeup">{t.cameras.hands_closeup}</option>
            <option value="side_hammers">{t.cameras.side_hammers}</option>
          </select>

          <select
            className="select select--xs compact-select"
            value={backdropPreset}
            aria-label={t.topbar.backdropLabel}
            onChange={(e) => onChangeBackdropPreset(e.target.value as BackdropPreset)}
          >
            <option value="concert_dark">{t.backdrops.concert_dark}</option>
            <option value="studio_warm">{t.backdrops.studio_warm}</option>
            <option value="transparent">{t.backdrops.transparent}</option>
            <option value="chroma_green">{t.backdrops.chroma_green}</option>
          </select>

          <button
            type="button"
            className="btn btn--xs btn--accent"
            onClick={onEnterStageMode}
          >
            <Maximize2 size={11} />
            <span>{t.topbar.stageMode}</span>
          </button>

          <nav className="drawer-tabs">
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'repertoire' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('repertoire')}
              title={t.drawers.repertoire}
            >
              <FileMusic size={12} />
              <span>{t.drawerTabs.repertoire}</span>
            </button>
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'humming' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('humming')}
              title={t.drawers.humming}
            >
              <Mic size={12} />
              <span>{t.drawerTabs.humming}</span>
            </button>
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'lab' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('lab')}
              title={t.drawers.lab}
            >
              <Waves size={12} />
              <span>{t.drawerTabs.lab}</span>
            </button>
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'feel' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('feel')}
              title={t.drawers.feel}
            >
              <Sliders size={12} />
              <span>{t.drawerTabs.feel}</span>
            </button>
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'settings' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('settings')}
              title={t.drawers.settings}
            >
              <Settings size={12} />
              <span>{t.drawerTabs.settings}</span>
            </button>
            <button
              type="button"
              className={`drawer-tab ${activeDrawer === 'wiki' ? 'is-active' : ''}`}
              onClick={() => onToggleDrawer('wiki')}
              title={t.drawers.wiki}
            >
              <BookOpen size={12} />
              <span>{t.drawerTabs.wiki}</span>
            </button>
          </nav>
        </div>
      </div>
    </header>
  );
};
