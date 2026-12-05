import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Minimize2, X } from 'lucide-react';
import { unstrungApi, unstrungWs, type WsConnectionState } from './api/client';
import { I18nProvider, useI18n } from './i18n';
import { StageViewport, type StageViewportHandle } from './scene/StageViewport';
import type {
  BackdropPreset,
  CameraPreset,
  StageInstrumentContext,
  StageViewMode,
} from './scene/StageTypes';
import {
  DEFAULT_CONDUCTOR_CONFIG,
  type ActionSequence,
  type AnalogForceSample,
  type ApiErrorPayload,
  type AudioEngineStatus,
  type BranchKind,
  type ConcertPiece,
  type ConductorConfig,
  type ConductorTelemetry,
  type ControlMode,
  type HandRole,
  type HardwareInputStatus,
  type HummingAction,
  type HummingCaptureStatus,
  type HummingTranscription,
  type InstrumentBlend,
  type InstrumentCategory,
  type KeyKind,
  type UnstrungActFile,
  type PieceSummary,
  type RecordAction,
  type TransportAction,
} from './types/protocol';
import { AnalogInputBridge } from './input/AnalogInputBridge';
import { ErrorBannerStack } from './components/ErrorBanner';
import { ConcertHud } from './components/ConcertHud';
import { QuickHumOverlay } from './components/QuickHumOverlay';
import { TopControlBar, type DrawerId } from './components/TopControlBar';
import { BottomPerformanceStrip } from './components/BottomPerformanceStrip';
import { TypingFloatingBar } from './components/TypingFloatingBar';
import { RepertoireDrawer, type MeasureLoopRange } from './components/RepertoireDrawer';
import { HummingStudioDrawer } from './components/HummingStudioDrawer';
import { LabDrawer } from './components/LabDrawer';
import { FeelTunerDrawer } from './components/FeelTunerDrawer';
import { SettingsDrawer } from './components/SettingsDrawer';
import { WikiDrawer } from './components/WikiDrawer';
import { downloadBlob, extractErrorMessage } from './utils/musicFormat';

function classifyHardwareKeyKind(e: KeyboardEvent): KeyKind {
  if (e.code === 'Space') return 'space';
  if (e.code === 'Enter') return 'enter';
  if (e.code === 'Backspace') return 'backspace';
  if (e.key === ',') return 'punct_comma';
  if (e.key === '.') return 'punct_period';
  if (e.key === '?') return 'punct_question';
  if (e.key === '!') return 'punct_exclaim';
  if (e.ctrlKey || e.metaKey || e.altKey || e.key.length > 1) return 'control';
  return 'char';
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.dataset.unstrungTyping === 'true') return true;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

function extractGainsFromBlend(blend: InstrumentBlend): Record<number, number> {
  const out: Record<number, number> = {
    0: blend.piano,
    1: blend.strings,
    2: blend.erhu,
    3: blend.guzheng,
    4: blend.clarinet,
  };
  if (blend.channelGains) {
    for (const [k, v] of Object.entries(blend.channelGains)) {
      const ch = Number(k);
      if (Number.isFinite(ch) && typeof v === 'number') {
        out[ch] = v;
      }
    }
  }
  return out;
}

const WorkstationShell: React.FC = () => {
  const { locale, setLocale, t } = useI18n();
  const stageRef = useRef<StageViewportHandle | null>(null);

  const [wsState, setWsState] = useState<WsConnectionState>('connecting');
  const [wsLatencyMs, setWsLatencyMs] = useState<number | null>(null);
  const [audioStatus, setAudioStatus] = useState<AudioEngineStatus | null>(null);
  const [llmConfigured, setLlmConfigured] = useState(false);
  const [gpuWorkerConfigured, setGpuWorkerConfigured] = useState(false);
  const [s1Status, setS1Status] = useState<'rules' | 'llm' | 'err'>('rules');
  const [s1ErrorDetail, setS1ErrorDetail] = useState('');
  const [recordedTakesCount, setRecordedTakesCount] = useState(0);

  const [pieces, setPieces] = useState<PieceSummary[]>([]);
  const [activePiece, setActivePiece] = useState<ConcertPiece | null>(null);
  const [telemetry, setTelemetry] = useState<ConductorTelemetry | null>(null);
  const [hummingStatus, setHummingStatus] = useState<HummingCaptureStatus | null>(null);
  const [lastTranscription, setLastTranscription] = useState<HummingTranscription | null>(null);

  const [conductorConfig, setConductorConfig] = useState<ConductorConfig>(
    DEFAULT_CONDUCTOR_CONFIG,
  );
  const [channelGains, setChannelGains] = useState<Record<number, number>>({ 0: 1.0 });
  const [activeBranch, setActiveBranch] = useState<BranchKind>('standard');
  const [vampHold, setVampHold] = useState(false);

  const [viewMode, setViewMode] = useState<StageViewMode>('alien');
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('concert_3q');
  const [backdropPreset, setBackdropPreset] = useState<BackdropPreset>('concert_dark');
  const [showEnergyRibbons, setShowEnergyRibbons] = useState(true);
  const [workbenchOpen, setWorkbenchOpen] = useState(false);
  const [quickHumOpen, setQuickHumOpen] = useState(false);
  const [stageMode4k, setStageMode4k] = useState(false);
  const [bottomCollapsed, setBottomCollapsed] = useState(false);
  const [activeDrawer, setActiveDrawer] = useState<DrawerId | null>(null);

  const [hardwareStatus, setHardwareStatus] = useState<HardwareInputStatus | null>(null);
  const [liveAnalogSample, setLiveAnalogSample] = useState<AnalogForceSample | null>(null);
  const [liveAnalogPressure, setLiveAnalogPressure] = useState(0);
  const [forceTouchSupported, setForceTouchSupported] = useState(false);

  const [loopRange, setLoopRange] = useState<MeasureLoopRange | null>(null);
  const lastLoopSeekRef = useRef<number>(0);

  const [transientErrors, setTransientErrors] = useState<ApiErrorPayload[]>([]);
  const [lastWsError, setLastWsError] = useState<{ seq: number; error: ApiErrorPayload } | null>(
    null,
  );
  const wsErrorSeqRef = useRef(0);
  const keyDownTimesRef = useRef<Map<string, number>>(new Map());
  const modeRef = useRef<ControlMode>(conductorConfig.mode);
  modeRef.current = conductorConfig.mode;
  const stageMode4kRef = useRef(stageMode4k);
  stageMode4kRef.current = stageMode4k;
  const quickHumOpenRef = useRef(quickHumOpen);
  quickHumOpenRef.current = quickHumOpen;
  const preShowcaseModeRef = useRef<ControlMode>('free_conductor');
  const lastAnalogUiUpdateRef = useRef(0);

  // Piece switching race guard refs
  const pendingPieceIdRef = useRef<string | null>(null);
  const pendingPieceTimerRef = useRef<number | null>(null);
  const fetchSeqRef = useRef<number>(0);

  // System 1 speculative 7-branch lookahead & DPO take tracking refs
  const prefetchedBranchesRef = useRef<Set<string>>(new Set());
  const prefetchInFlightRef = useRef<Set<string>>(new Set());
  const lastMeasureSeenRef = useRef<{ pieceId: string; measureIndex: number } | null>(null);

  // Local channel gain edit debounce & direct-note active channel tracking
  const lastLocalGainEditRef = useRef<number>(0);
  const channelGainsRef = useRef<Record<number, number>>(channelGains);
  channelGainsRef.current = channelGains;
  const directNoteChannelsRef = useRef<Map<number, number[]>>(new Map());

  // Track last hand role per MIDI note for 88-key mirror highlighting
  const activeNoteHandsRef = useRef<Map<number, HandRole>>(new Map());
  const [activeNoteHands, setActiveNoteHands] = useState<Map<number, HandRole>>(new Map());

  const pushError = useCallback((err: ApiErrorPayload) => {
    setLastWsError({ seq: ++wsErrorSeqRef.current, error: err });
    setTransientErrors((prev) => [...prev.slice(-3), err]);
  }, []);

  const refreshRepertoire = useCallback(async () => {
    try {
      const list = await unstrungApi.listRepertoire();
      setPieces(list);
    } catch {
      // ignore if backend still initializing
    }
  }, []);

  const fetchActivePiece = useCallback(async (pieceId: string) => {
    const seq = ++fetchSeqRef.current;
    try {
      const piece = await unstrungApi.getPiece(pieceId);
      if (seq !== fetchSeqRef.current) return;
      if (pendingPieceIdRef.current && pendingPieceIdRef.current !== piece.id) return;
      setActivePiece(piece);
    } catch {
      // ignore if backend still initializing
    }
  }, []);

  // Initialize WebSocket connection & handlers
  useEffect(() => {
    unstrungWs.setHandlers({
      onStateChange: setWsState,
      onLatency: setWsLatencyMs,
      onHello: (msg) => {
        if (!window.localStorage.getItem('unstrung.locale')) {
          setLocale(msg.locale);
        }
        if (msg.activePieceId && !pendingPieceIdRef.current) {
          void fetchActivePiece(msg.activePieceId);
        }
        void refreshRepertoire();
      },
      onStatus: (msg) => {
        setAudioStatus(msg.audio);
        setLlmConfigured(msg.llmConfigured);
        setGpuWorkerConfigured(msg.gpuWorkerConfigured);
      },
      onTelemetry: (tel) => {
        if (pendingPieceIdRef.current !== null) {
          if (tel.pieceId === pendingPieceIdRef.current) {
            pendingPieceIdRef.current = null;
            if (pendingPieceTimerRef.current !== null) {
              window.clearTimeout(pendingPieceTimerRef.current);
              pendingPieceTimerRef.current = null;
            }
          } else {
            // Drop stale in-flight telemetry from old piece during switch
            return;
          }
        }

        setTelemetry(tel);
        setActiveBranch(tel.activeBranch);
        setVampHold(tel.vampHold);

        if (performance.now() - lastLocalGainEditRef.current > 300) {
          setChannelGains(extractGainsFromBlend(tel.instrumentBlend));
        }
        stageRef.current?.updateTelemetry(tel);
      },
      onActionEvent: (ev) => {
        if (ev.isNoteOn && ev.velocity > 0) {
          activeNoteHandsRef.current.set(ev.midi, ev.hand);
          setActiveNoteHands(new Map(activeNoteHandsRef.current));
        }
        stageRef.current?.handleActionEvent(ev);
      },
      onHummingStatus: setHummingStatus,
      onHardwareStatus: setHardwareStatus,
      onError: pushError,
    });
    unstrungWs.connect();

    void refreshRepertoire();
    void unstrungApi
      .getHardwareInputs()
      .then(setHardwareStatus)
      .catch(() => {
        // Hardware endpoint may still be starting up
      });

    unstrungApi
      .getHealth()
      .then((h) => {
        if (h.audio) setAudioStatus(h.audio);
        if (typeof h.llmConfigured === 'boolean') setLlmConfigured(h.llmConfigured);
        if (typeof h.gpuWorkerConfigured === 'boolean') {
          setGpuWorkerConfigured(h.gpuWorkerConfigured);
        }
        if (h.activePieceId && !pendingPieceIdRef.current) {
          void fetchActivePiece(h.activePieceId);
        }
      })
      .catch(() => {
        // Global banner indicates offline status cleanly
      });

    return () => {
      if (pendingPieceTimerRef.current !== null) {
        window.clearTimeout(pendingPieceTimerRef.current);
      }
      unstrungWs.dispose();
    };
  }, [fetchActivePiece, pushError, refreshRepertoire, setLocale]);

  // Keep activePiece synced & track real phrase takes for DPO
  useEffect(() => {
    if (
      !pendingPieceIdRef.current &&
      telemetry?.pieceId &&
      telemetry.pieceId !== activePiece?.id
    ) {
      void fetchActivePiece(telemetry.pieceId);
    }

    if (!telemetry?.pieceId) return;
    const prev = lastMeasureSeenRef.current;
    if (!prev || prev.pieceId !== telemetry.pieceId) {
      lastMeasureSeenRef.current = {
        pieceId: telemetry.pieceId,
        measureIndex: telemetry.measureIndex,
      };
      setRecordedTakesCount(0);
      return;
    }
    if (
      telemetry.measureIndex !== prev.measureIndex &&
      (telemetry.zeroGateOpen || telemetry.isReplaying)
    ) {
      lastMeasureSeenRef.current = {
        pieceId: telemetry.pieceId,
        measureIndex: telemetry.measureIndex,
      };
      setRecordedTakesCount((c) => c + 1);
    }
  }, [
    telemetry?.pieceId,
    telemetry?.measureIndex,
    telemetry?.zeroGateOpen,
    telemetry?.isReplaying,
    activePiece?.id,
    fetchActivePiece,
  ]);

  // System 1 Automatic Speculative 7-Branch Lookahead (1 measure ahead during live play)
  useEffect(() => {
    if (!llmConfigured) {
      setS1Status('rules');
      setS1ErrorDetail('');
      prefetchedBranchesRef.current.clear();
      return;
    }
    if (!activePiece || !telemetry || activePiece.measures.length === 0) return;
    if (
      conductorConfig.mode !== 'free_conductor' &&
      conductorConfig.mode !== 'typing_music'
    ) {
      return;
    }
    const isActivelyPlaying =
      telemetry.zeroGateOpen || telemetry.measureIndex > 0 || telemetry.beatInMeasure > 0.05;
    if (!isActivelyPlaying) return;

    const total = activePiece.measures.length;
    const nextMeasure = (telemetry.measureIndex + 1) % total;
    const cacheKey = `${activePiece.id}:${nextMeasure}`;

    if (
      prefetchedBranchesRef.current.has(cacheKey) ||
      prefetchInFlightRef.current.has(cacheKey)
    ) {
      return;
    }

    prefetchInFlightRef.current.add(cacheKey);
    void unstrungApi
      .generateBranches(activePiece.id, nextMeasure)
      .then(() => {
        prefetchedBranchesRef.current.add(cacheKey);
        setS1Status('llm');
        setS1ErrorDetail('');
      })
      .catch((err) => {
        // Record attempted key to avoid 60Hz retry storms; surface amber S1: ERR pill cleanly while rules stay active
        prefetchedBranchesRef.current.add(cacheKey);
        setS1Status('err');
        setS1ErrorDetail(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        prefetchInFlightRef.current.delete(cacheKey);
      });
  }, [
    activePiece,
    conductorConfig.mode,
    llmConfigured,
    telemetry?.measureIndex,
    telemetry?.zeroGateOpen,
    telemetry?.beatInMeasure,
  ]);

  const handleMuteNow = useCallback(() => {
    unstrungWs.sendRawKey({
      action: 'down',
      code: 'Escape',
      timestampMs: performance.now(),
      keyKind: 'control',
      dwellMs: 0,
    });
    unstrungWs.transport('pause');
  }, []);

  // Interactive practice loop enforcement from Repertoire Coach timeline
  useEffect(() => {
    if (!loopRange || !telemetry) return;
    if (telemetry.pieceId !== loopRange.pieceId) {
      setLoopRange(null);
      return;
    }
    if (telemetry.measureIndex > loopRange.endMeasure) {
      const now = performance.now();
      if (now - lastLoopSeekRef.current > 250) {
        lastLoopSeekRef.current = now;
        unstrungWs.transport('seek_measure', loopRange.startMeasure);
      }
    }
  }, [loopRange, telemetry]);

  // Global keyboard handler (Tab lid toggle, Alt+H quick hum, free_conductor / typing_music + Esc immediate mute & exit 4K Stage Mode)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (stageMode4kRef.current) {
          setStageMode4k(false);
        }
        if (quickHumOpenRef.current) {
          unstrungWs.hummingCapture('discard');
          setQuickHumOpen(false);
        }
        if (
          modeRef.current === 'typing_music' ||
          (e.target instanceof HTMLElement && e.target.dataset.unstrungTyping === 'true')
        ) {
          handleMuteNow();
        }
        return;
      }

      if (e.key === 'Tab' && !e.altKey && !e.ctrlKey && !e.metaKey) {
        if (!isEditableElement(e.target) && !stageMode4kRef.current) {
          e.preventDefault();
          setWorkbenchOpen((prev) => !prev);
        }
        return;
      }

      if (
        e.altKey &&
        !e.ctrlKey &&
        !e.metaKey &&
        (e.code === 'KeyH' || e.key.toLowerCase() === 'h')
      ) {
        if (!isEditableElement(e.target) && !stageMode4kRef.current) {
          e.preventDefault();
          setQuickHumOpen((prev) => !prev);
        }
        return;
      }

      if (e.repeat) return;
      if (isEditableElement(e.target)) return;
      if (modeRef.current !== 'free_conductor' && modeRef.current !== 'typing_music') return;

      const now = performance.now();
      keyDownTimesRef.current.set(e.code, now);
      unstrungWs.sendRawKey({
        action: 'down',
        code: e.code,
        timestampMs: now,
        keyKind: classifyHardwareKeyKind(e),
        dwellMs: 0,
      });
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Tab') return;
      if (isEditableElement(e.target)) return;
      if (modeRef.current !== 'free_conductor' && modeRef.current !== 'typing_music') return;

      const now = performance.now();
      const downAt = keyDownTimesRef.current.get(e.code);
      keyDownTimesRef.current.delete(e.code);
      const dwellMs = downAt !== undefined ? Math.max(0, now - downAt) : 0;

      unstrungWs.sendRawKey({
        action: 'up',
        code: e.code,
        timestampMs: now,
        keyKind: classifyHardwareKeyKind(e),
        dwellMs,
      });
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [handleMuteNow]);

  // Continuous Analog Input Bridge (macOS Force Touch Trackpad + Pointer Pressure + on-demand Gamepad)
  useEffect(() => {
    const stageElement = stageRef.current?.getElement();
    if (!stageElement) return;

    const bridge = new AnalogInputBridge({
      stageElement,
      onAnalogForce: (sample) => {
        unstrungWs.sendAnalogForce(sample);
        const now = performance.now();
        if (sample.pressure <= 0.005 || now - lastAnalogUiUpdateRef.current >= 32) {
          lastAnalogUiUpdateRef.current = now;
          setLiveAnalogSample(sample);
        }
      },
      onStagePressure: (pressure, bend) => {
        stageRef.current?.setAnalogPressure(pressure, bend);
        const now = performance.now();
        if (pressure <= 0.005 || now - lastAnalogUiUpdateRef.current >= 32) {
          lastAnalogUiUpdateRef.current = now;
          setLiveAnalogPressure(pressure);
        }
      },
      onGamepadState: (gp) => {
        unstrungWs.sendGamepad(gp);
      },
      onForceTouchCapability: (supported) => {
        setForceTouchSupported(supported);
      },
    });

    return () => {
      bridge.dispose();
    };
  }, []);

  const handleUpdateConductorConfig = useCallback((next: ConductorConfig) => {
    setConductorConfig(next);
    unstrungWs.setConductorConfig(next);
  }, []);

  const handleUpdateChannelGains = useCallback((next: Record<number, number>) => {
    lastLocalGainEditRef.current = performance.now();
    setChannelGains(next);
    unstrungWs.setChannelGains(next);
  }, []);

  const handleSoloChannel = useCallback(
    (channel: number) => {
      const next: Record<number, number> = {};
      for (const ch of [0, 1, 2, 3, 4]) {
        next[ch] = 0;
      }
      for (const sb of audioStatus?.soundbanks ?? []) {
        next[sb.channel] = 0;
      }
      for (const k of Object.keys(channelGainsRef.current)) {
        const ch = Number(k);
        if (Number.isFinite(ch)) next[ch] = 0;
      }
      next[channel] = 1.0;
      handleUpdateChannelGains(next);
    },
    [audioStatus?.soundbanks, handleUpdateChannelGains],
  );

  const handleToggleLayerChannel = useCallback(
    (channel: number) => {
      const current = channelGainsRef.current;
      const prevGain = current[channel] ?? 0;
      const next: Record<number, number> = { ...current };
      next[channel] = prevGain > 0.02 ? 0.0 : 0.85;
      handleUpdateChannelGains(next);
    },
    [handleUpdateChannelGains],
  );

  const handleChangeBranch = useCallback((branch: BranchKind, hold: boolean) => {
    setActiveBranch(branch);
    setVampHold(hold);
    unstrungWs.setActiveBranch(branch, hold);
  }, []);

  const handleSelectPiece = useCallback(
    (pieceId: string) => {
      pendingPieceIdRef.current = pieceId;
      if (pendingPieceTimerRef.current !== null) {
        window.clearTimeout(pendingPieceTimerRef.current);
      }
      pendingPieceTimerRef.current = window.setTimeout(() => {
        pendingPieceIdRef.current = null;
        pendingPieceTimerRef.current = null;
      }, 2500);

      setLoopRange(null);
      unstrungWs.selectPiece(pieceId);
      void fetchActivePiece(pieceId);
    },
    [fetchActivePiece],
  );

  const handleLoadPieceOntoStage = useCallback(
    (piece: ConcertPiece) => {
      pendingPieceIdRef.current = piece.id;
      if (pendingPieceTimerRef.current !== null) {
        window.clearTimeout(pendingPieceTimerRef.current);
      }
      pendingPieceTimerRef.current = window.setTimeout(() => {
        pendingPieceIdRef.current = null;
        pendingPieceTimerRef.current = null;
      }, 2500);

      setActivePiece(piece);
      setLoopRange(null);
      unstrungWs.selectPiece(piece.id);
      void refreshRepertoire();
    },
    [refreshRepertoire],
  );

  const handleTransport = useCallback(
    (action: TransportAction, measureIndex?: number) => {
      if (action === 'play') {
        if (conductorConfig.mode !== 'showcase_replay') {
          preShowcaseModeRef.current = conductorConfig.mode;
          handleUpdateConductorConfig({ ...conductorConfig, mode: 'showcase_replay' });
        }
        unstrungWs.transport('play', measureIndex);
        return;
      }
      if (action === 'pause' && conductorConfig.mode === 'showcase_replay') {
        unstrungWs.transport('pause', measureIndex);
        const restoreMode =
          preShowcaseModeRef.current === 'showcase_replay'
            ? 'free_conductor'
            : preShowcaseModeRef.current;
        handleUpdateConductorConfig({ ...conductorConfig, mode: restoreMode });
        return;
      }
      unstrungWs.transport(action, measureIndex);
    },
    [conductorConfig, handleUpdateConductorConfig],
  );

  const handleRecordAction = useCallback((action: RecordAction) => {
    if (action === 'replay') {
      setRecordedTakesCount((c) => c + 1);
    } else if (action === 'clear') {
      setRecordedTakesCount(0);
    }
    unstrungWs.actionRecord(action);
  }, []);

  const handleHummingAction = useCallback((action: HummingAction) => {
    unstrungWs.hummingCapture(action);
  }, []);

  const isShowcasePlaying = conductorConfig.mode === 'showcase_replay';

  const handleToggleShowcase = useCallback(() => {
    if (conductorConfig.mode === 'showcase_replay') {
      unstrungWs.transport('pause');
      const restoreMode =
        preShowcaseModeRef.current === 'showcase_replay'
          ? 'free_conductor'
          : preShowcaseModeRef.current;
      handleUpdateConductorConfig({ ...conductorConfig, mode: restoreMode });
    } else {
      preShowcaseModeRef.current = conductorConfig.mode;
      handleUpdateConductorConfig({ ...conductorConfig, mode: 'showcase_replay' });
      unstrungWs.transport('play');
    }
  }, [conductorConfig, handleUpdateConductorConfig]);

  const handleQuickHumPieceReady = useCallback(
    (piece: ConcertPiece, recommendedGains: Record<number, number>) => {
      setActivePiece(piece);
      handleSelectPiece(piece.id);
      void refreshRepertoire();
      handleUpdateConductorConfig({ ...conductorConfig, mode: 'free_conductor' });
      handleUpdateChannelGains(recommendedGains);
    },
    [
      conductorConfig,
      handleSelectPiece,
      handleUpdateChannelGains,
      handleUpdateConductorConfig,
      refreshRepertoire,
    ],
  );

  const openSettingsUnderLid = useCallback(() => {
    setWorkbenchOpen(true);
    setActiveDrawer('settings');
  }, []);

  const handleExportMidi = async () => {
    try {
      const blob = await unstrungApi.downloadRecordingMidi();
      downloadBlob(blob, `${activePiece?.id || 'unstrung'}-performance.mid`);
    } catch (err) {
      pushError(extractErrorMessage(err));
    }
  };

  const handleExportJson = async () => {
    try {
      const seq = await unstrungApi.getRecording();
      const blob = new Blob([JSON.stringify(seq, null, 2)], { type: 'application/json' });
      downloadBlob(blob, `${seq.pieceId || activePiece?.id || 'unstrung'}.unstrung-action.json`);
    } catch (err) {
      pushError(extractErrorMessage(err));
    }
  };

  const handleImportRecordingJson = async (file: File) => {
    try {
      const text = await file.text();
      const seq = JSON.parse(text) as ActionSequence;
      await unstrungApi.importRecording(seq);
      unstrungWs.actionRecord('replay');
    } catch (err) {
      pushError(extractErrorMessage(err));
    }
  };

  const handleExportUnstrungAct = async () => {
    try {
      const act = await unstrungApi.getUnstrungAct();
      const blob = new Blob([JSON.stringify(act, null, 2)], { type: 'application/json' });
      downloadBlob(blob, `${act.pieceId || activePiece?.id || 'unstrung'}.unstrung-act.json`);
    } catch (err) {
      pushError(extractErrorMessage(err));
    }
  };

  const handleImportUnstrungAct = async (file: File) => {
    try {
      const text = await file.text();
      const act = JSON.parse(text) as UnstrungActFile;
      await unstrungApi.importUnstrungAct(act);
      unstrungWs.actionRecord('replay');
    } catch (err) {
      pushError(extractErrorMessage(err));
    }
  };

  const handleDirectNote = useCallback((midi: number, velocity: number, isNoteOn: boolean) => {
    if (isNoteOn && velocity > 0) {
      const gains = channelGainsRef.current;
      const activeChannels = Object.entries(gains)
        .filter(([, g]) => typeof g === 'number' && g > 0.02)
        .map(([ch]) => Number(ch))
        .filter((ch) => Number.isFinite(ch));
      const targets = activeChannels.length > 0 ? activeChannels : [0];
      directNoteChannelsRef.current.set(midi, targets);
      for (const ch of targets) {
        unstrungWs.sendDirectNote(ch, midi, velocity, true);
      }
    } else {
      const targets = directNoteChannelsRef.current.get(midi) ?? [0];
      directNoteChannelsRef.current.delete(midi);
      for (const ch of targets) {
        unstrungWs.sendDirectNote(ch, midi, 0, false);
      }
    }
  }, []);

  const handleTriggerChordPad = useCallback(
    (rootRelPc: number, quality: string, velocity: number, isNoteOn: boolean) => {
      unstrungWs.triggerChordPad(rootRelPc, quality, velocity, isNoteOn);
    },
    [],
  );

  const handlePhaseWheel = useCallback((delta: number, velocity: number) => {
    unstrungWs.sendPhaseWheel(delta, velocity);
  }, []);

  const handleMouseBaton = useCallback(
    (
      dx: number,
      dy: number,
      xNorm: number,
      yNorm: number,
      wheelDelta: number,
      leftDown: boolean,
      rightDown: boolean,
    ) => {
      if (!conductorConfig.mouseBatonEnabled) return;
      unstrungWs.sendMouseBaton({ dx, dy, xNorm, yNorm, wheelDelta, leftDown, rightDown });
    },
    [conductorConfig.mouseBatonEnabled],
  );

  const handleLoadGlbFile = async (file: File) => {
    if (!stageRef.current) return;
    const res = await stageRef.current.loadExternalModel(file);
    if (!res.loaded) {
      pushError({
        code: 'STAGE_MODEL_ERROR',
        message: t.banners.customModelFallback,
        detail: res.message,
      });
    }
  };

  const instrumentContext = useMemo<StageInstrumentContext>(() => {
    const soundbanks = audioStatus?.soundbanks ?? [];
    const activeEntries: Array<{ channel: number; name: string; category: InstrumentCategory; gain: number }> = [];

    for (const sb of soundbanks) {
      const g = channelGains[sb.channel] ?? 0;
      if (g > 0.02) {
        activeEntries.push({
          channel: sb.channel,
          name: sb.name || sb.instrument,
          category: sb.category ?? 'keyboard',
          gain: g,
        });
      }
    }

    activeEntries.sort((a, b) => b.gain - a.gain || a.channel - b.channel);
    const primary = activeEntries[0] ?? {
      channel: 0,
      name: soundbanks[0]?.name || t.feel.instruments.piano,
      category: soundbanks[0]?.category ?? 'keyboard',
      gain: 1.0,
    };

    return {
      locale,
      homeTonicPc: activePiece?.homeTonicPc ?? 0,
      isMinorMode: activePiece?.isMinorMode ?? false,
      activeInstrumentName: primary.name,
      activeCategory: primary.category,
      activeInstrumentNames:
        activeEntries.length > 0 ? activeEntries.map((e) => e.name) : [primary.name],
      activeBranch,
    };
  }, [
    activeBranch,
    activePiece?.homeTonicPc,
    activePiece?.isMinorMode,
    audioStatus?.soundbanks,
    channelGains,
    locale,
    t.feel.instruments.piano,
  ]);

  const toggleDrawer = (drawer: DrawerId) => {
    setActiveDrawer((prev) => (prev === drawer ? null : drawer));
  };

  const drawerTitle = activeDrawer ? t.drawers[activeDrawer] : '';

  return (
    <div
      className={`app-shell ${stageMode4k ? 'app-shell--stage-4k' : ''} ${
        !workbenchOpen && !stageMode4k ? 'app-shell--concert' : ''
      }`}
    >
      {workbenchOpen && !stageMode4k && (
        <TopControlBar
          pieces={pieces}
          activePiece={activePiece}
          telemetry={telemetry}
          conductorConfig={conductorConfig}
          channelGains={channelGains}
          wsState={wsState}
          wsLatencyMs={wsLatencyMs}
          audioStatus={audioStatus}
          llmConfigured={llmConfigured}
          gpuWorkerConfigured={gpuWorkerConfigured}
          s1Status={s1Status}
          s1ErrorDetail={s1ErrorDetail}
          viewMode={viewMode}
          cameraPreset={cameraPreset}
          backdropPreset={backdropPreset}
          activeDrawer={activeDrawer}
          onSelectPiece={handleSelectPiece}
          onTransport={handleTransport}
          onChangeMode={(mode) =>
            handleUpdateConductorConfig({ ...conductorConfig, mode })
          }
          onChangeAdvancement={(advancement) =>
            handleUpdateConductorConfig({ ...conductorConfig, advancement })
          }
          onRecordAction={handleRecordAction}
          onSoloChannel={handleSoloChannel}
          onToggleLayerChannel={handleToggleLayerChannel}
          onChangeViewMode={setViewMode}
          onChangeCameraPreset={setCameraPreset}
          onChangeBackdropPreset={setBackdropPreset}
          onEnterStageMode={() => {
            setActiveDrawer(null);
            setStageMode4k(true);
          }}
          onCloseLid={() => {
            setActiveDrawer(null);
            setWorkbenchOpen(false);
          }}
          onToggleDrawer={toggleDrawer}
        />
      )}

      {workbenchOpen && !stageMode4k && (
        <ErrorBannerStack
          wsState={wsState}
          audioStatus={audioStatus}
          transientErrors={transientErrors}
          onDismissError={(idx) =>
            setTransientErrors((prev) => prev.filter((_, i) => i !== idx))
          }
          onOpenSettings={() => setActiveDrawer('settings')}
        />
      )}

      <main className="stage-area">
        <StageViewport
          ref={stageRef}
          viewMode={viewMode}
          backdropPreset={backdropPreset}
          cameraPreset={cameraPreset}
          showEnergyRibbons={showEnergyRibbons}
          instrumentContext={instrumentContext}
          onDirectNote={handleDirectNote}
          onTriggerChordPad={handleTriggerChordPad}
          onPhaseWheel={handlePhaseWheel}
          onMouseBaton={handleMouseBaton}
          onModelDropFeedback={(res) => {
            if (!res.loaded) {
              pushError({
                code: 'STAGE_MODEL_ERROR',
                message: t.banners.customModelFallback,
                detail: res.message,
              });
            }
          }}
        />

        {/* Concert Lid Pure Concert Mode Minimal Frosted Overlay */}
        {!workbenchOpen && !stageMode4k && (
          <ConcertHud
            pieces={pieces}
            activePiece={activePiece}
            telemetry={telemetry}
            isShowcasePlaying={isShowcasePlaying}
            audioStatus={audioStatus}
            channelGains={channelGains}
            wsState={wsState}
            transientErrors={transientErrors}
            liveAnalogPressure={liveAnalogPressure}
            hardwareStatus={hardwareStatus}
            onSelectPiece={handleSelectPiece}
            onOpenQuickHum={() => setQuickHumOpen(true)}
            onToggleShowcase={handleToggleShowcase}
            onOpenWorkbench={() => setWorkbenchOpen(true)}
            onOpenSettingsUnderLid={openSettingsUnderLid}
            onDismissTransientError={(idx) =>
              setTransientErrors((prev) => prev.filter((_, i) => i !== idx))
            }
            onSoloChannel={handleSoloChannel}
            onToggleLayerChannel={handleToggleLayerChannel}
          />
        )}

        {/* 1-Click Hum 10s -> Play Immediately Floating Pill */}
        {!stageMode4k && (
          <QuickHumOverlay
            open={quickHumOpen}
            wsState={wsState}
            hummingStatus={hummingStatus}
            audioStatus={audioStatus}
            lastWsError={lastWsError}
            onHummingAction={handleHummingAction}
            onTranscriptionReady={setLastTranscription}
            onPieceReady={handleQuickHumPieceReady}
            onOpenSettingsUnderLid={openSettingsUnderLid}
            onClose={() => setQuickHumOpen(false)}
          />
        )}

        {/* 4K Broadcast / Stage Mode minimal corner exit pill */}
        {stageMode4k && (
          <div className="stage-4k-overlay">
            <select
              className="select select--xs"
              value={cameraPreset}
              onChange={(e) => setCameraPreset(e.target.value as CameraPreset)}
            >
              <option value="concert_3q">{t.cameras.concert_3q}</option>
              <option value="overhead_88">{t.cameras.overhead_88}</option>
              <option value="hands_closeup">{t.cameras.hands_closeup}</option>
              <option value="side_hammers">{t.cameras.side_hammers}</option>
            </select>
            <select
              className="select select--xs"
              value={backdropPreset}
              onChange={(e) => setBackdropPreset(e.target.value as BackdropPreset)}
            >
              <option value="concert_dark">{t.backdrops.concert_dark}</option>
              <option value="studio_warm">{t.backdrops.studio_warm}</option>
              <option value="transparent">{t.backdrops.transparent}</option>
              <option value="chroma_green">{t.backdrops.chroma_green}</option>
            </select>
            <button
              type="button"
              className="btn btn--xs btn--accent"
              onClick={() => setStageMode4k(false)}
              title={t.topbar.stageModeHint}
            >
              <Minimize2 size={12} />
              <span>{t.topbar.exitStageMode}</span>
            </button>
          </div>
        )}

        {/* Active Practice Loop Pill */}
        {workbenchOpen && !stageMode4k && loopRange && (
          <div className="loop-pill">
            <span>
              {t.repertoire.loopingBadge}: {loopRange.sectionName} (M
              {loopRange.startMeasure + 1}–{loopRange.endMeasure + 1})
            </span>
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => setLoopRange(null)}
            >
              {t.repertoire.stopLoop}
            </button>
          </div>
        )}

        {/* Dedicated Floating Typing-to-Music Stage Bar (automatically visible in typing_music mode) */}
        {!stageMode4k && conductorConfig.mode === 'typing_music' && (
          <TypingFloatingBar
            activePiece={activePiece}
            config={conductorConfig}
            telemetry={telemetry}
            llmConfigured={llmConfigured}
            onChangeSubMode={(typingSubMode) =>
              handleUpdateConductorConfig({ ...conductorConfig, typingSubMode })
            }
            onMuteNow={handleMuteNow}
            onRepertoireChanged={() => void refreshRepertoire()}
            onError={pushError}
          />
        )}

        {/* Right Product Drawer */}
        {workbenchOpen && !stageMode4k && activeDrawer && (
          <aside className="side-drawer" aria-label={drawerTitle}>
            <div className="side-drawer__header">
              <h3>{drawerTitle}</h3>
              <button
                type="button"
                className="btn btn--xs btn--icon"
                onClick={() => setActiveDrawer(null)}
                aria-label={t.common.close}
              >
                <X size={15} />
              </button>
            </div>
            <div className="side-drawer__body">
              {activeDrawer === 'repertoire' && (
                <RepertoireDrawer
                  activePiece={activePiece}
                  currentMeasureIndex={telemetry?.measureIndex ?? 0}
                  loopRange={loopRange}
                  onSelectPiece={handleSelectPiece}
                  onJumpToMeasure={(m) => handleTransport('seek_measure', m)}
                  onToggleLoopRange={setLoopRange}
                  onRepertoireChanged={() => void refreshRepertoire()}
                  onOpenSettings={() => setActiveDrawer('settings')}
                />
              )}
              {activeDrawer === 'humming' && (
                <HummingStudioDrawer
                  hummingStatus={hummingStatus}
                  lastTranscription={lastTranscription}
                  onTranscriptionReady={setLastTranscription}
                  onHummingAction={handleHummingAction}
                  onLoadPieceOntoStage={handleLoadPieceOntoStage}
                  onOpenSettings={() => setActiveDrawer('settings')}
                />
              )}
              {activeDrawer === 'lab' && (
                <LabDrawer
                  lastTranscription={lastTranscription}
                  onLoadPieceOntoStage={handleLoadPieceOntoStage}
                  onOpenSettings={() => setActiveDrawer('settings')}
                />
              )}
              {activeDrawer === 'feel' && (
                <FeelTunerDrawer
                  config={conductorConfig}
                  channelGains={channelGains}
                  audioStatus={audioStatus}
                  activeBranch={activeBranch}
                  vampHold={vampHold}
                  telemetry={telemetry}
                  activePiece={activePiece}
                  showEnergyRibbons={showEnergyRibbons}
                  recordedTakesCount={recordedTakesCount}
                  onUpdateConfig={handleUpdateConductorConfig}
                  onUpdateChannelGains={handleUpdateChannelGains}
                  onSoloChannel={handleSoloChannel}
                  onChangeBranch={handleChangeBranch}
                  onRecordAction={handleRecordAction}
                  onMuteNow={handleMuteNow}
                  onExportMidi={() => void handleExportMidi()}
                  onExportJson={() => void handleExportJson()}
                  onImportRecordingJson={(f) => void handleImportRecordingJson(f)}
                  onExportUnstrungAct={() => void handleExportUnstrungAct()}
                  onImportUnstrungAct={(f) => void handleImportUnstrungAct(f)}
                  onToggleEnergyRibbons={() => setShowEnergyRibbons((prev) => !prev)}
                  onRepertoireChanged={() => void refreshRepertoire()}
                  onOpenSettings={() => setActiveDrawer('settings')}
                />
              )}
              {activeDrawer === 'settings' && (
                <SettingsDrawer
                  audioStatus={audioStatus}
                  hardwareStatus={hardwareStatus}
                  liveAnalogSample={liveAnalogSample}
                  forceTouchSupported={forceTouchSupported}
                  onHardwareStatusUpdated={setHardwareStatus}
                  onAudioStatusUpdated={setAudioStatus}
                  onLoadGlbFile={(file) => void handleLoadGlbFile(file)}
                  onResetBuiltInPiano={() => stageRef.current?.resetBuiltInModel()}
                />
              )}
              {activeDrawer === 'wiki' && (
                <WikiDrawer
                  activeMode={conductorConfig.mode}
                  viewMode={viewMode}
                  audioStatus={audioStatus}
                  telemetry={telemetry}
                  llmConfigured={llmConfigured}
                  gpuWorkerConfigured={gpuWorkerConfigured}
                  s1Status={s1Status}
                  onSelectMode={(mode) =>
                    handleUpdateConductorConfig({ ...conductorConfig, mode })
                  }
                  onToggleViewMode={() =>
                    setViewMode((prev) => (prev === 'alien' ? 'piano' : 'alien'))
                  }
                  onOpenSettings={() => setActiveDrawer('settings')}
                  onClose={() => setActiveDrawer(null)}
                />
              )}
            </div>
          </aside>
        )}
      </main>

      {workbenchOpen && !stageMode4k && (
        <BottomPerformanceStrip
          activePiece={activePiece}
          telemetry={telemetry}
          activeNoteHands={activeNoteHands}
          collapsed={bottomCollapsed}
          onToggleCollapse={() => setBottomCollapsed((prev) => !prev)}
          onDirectNote={handleDirectNote}
        />
      )}
    </div>
  );
};

export const App: React.FC = () => (
  <I18nProvider>
    <WorkstationShell />
  </I18nProvider>
);

export default App;
