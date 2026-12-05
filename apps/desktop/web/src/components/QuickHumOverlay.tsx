import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  Loader2,
  Mic,
  Settings,
  Sparkles,
  Square,
  Upload,
  X,
} from 'lucide-react';
import { unstrungApi, type WsConnectionState } from '../api/client';
import { useI18n } from '../i18n';
import type {
  ApiErrorPayload,
  AudioEngineStatus,
  ConcertPiece,
  HummingAction,
  HummingCaptureStatus,
  HummingTranscription,
  SoundBankStatus,
  StoryboardPlan,
} from '../types/protocol';
import { extractErrorMessage, formatKeySignature } from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

type QuickHumPhase =
  | 'recording'
  | 'stopping'
  | 'transcribing'
  | 'arranging'
  | 'ready'
  | 'error';

interface QuickHumOverlayProps {
  open: boolean;
  wsState: WsConnectionState;
  hummingStatus: HummingCaptureStatus | null;
  audioStatus: AudioEngineStatus | null;
  lastWsError: { seq: number; error: ApiErrorPayload } | null;
  onHummingAction: (action: HummingAction) => void;
  onTranscriptionReady: (t: HummingTranscription) => void;
  onPieceReady: (piece: ConcertPiece, recommendedGains: Record<number, number>) => void;
  onOpenSettingsUnderLid: () => void;
  onClose: () => void;
}

const MIN_ARRANGE_SEC = 1.5;
const AUTO_ARRANGE_SEC = 12.0;
const RMS_BAR_WEIGHTS = [0.42, 0.68, 0.92, 1.0, 0.86, 0.74, 0.96, 0.88, 0.64, 0.48];

function matchesAnyKeyword(text: string, words: string[]): boolean {
  return words.some((w) => text.includes(w));
}

export function recommendGainsFromStoryboard(
  plan: StoryboardPlan,
  soundbanks: SoundBankStatus[],
): Record<number, number> {
  const next: Record<number, number> = {};
  for (const sb of soundbanks) {
    next[sb.channel] = 0;
  }
  for (const ch of [0, 1, 2, 3, 4]) {
    if (!(ch in next)) next[ch] = 0;
  }

  const tokens = plan.sections
    .flatMap((s) => s.instruments)
    .map((inst) => inst.toLowerCase());

  let matchedAny = false;
  for (const sb of soundbanks) {
    const label = `${sb.instrument} ${sb.name}`.toLowerCase();
    for (const tok of tokens) {
      const hit =
        tok.includes(sb.instrument.toLowerCase()) ||
        tok.includes(sb.name.toLowerCase()) ||
        (sb.category === 'keyboard' &&
          matchesAnyKeyword(tok, ['piano', '钢琴', 'keyboard', 'grand'])) ||
        (sb.category === 'bowed_string' &&
          ((label.includes('erhu') || label.includes('二胡'))
            ? matchesAnyKeyword(tok, ['erhu', '二胡'])
            : matchesAnyKeyword(tok, ['string', '弦乐', 'violin', 'cello', 'ensemble']))) ||
        (sb.category === 'plucked_string' &&
          matchesAnyKeyword(tok, ['guzheng', '古筝', 'harp', '竖琴', 'pipa', '琵琶', 'guitar', '吉他', 'koto'])) ||
        (sb.category === 'woodwind' &&
          matchesAnyKeyword(tok, ['clarinet', '单簧管', 'flute', '长笛', 'woodwind'])) ||
        (sb.category === 'brass' &&
          matchesAnyKeyword(tok, ['horn', '圆号', 'brass', 'trumpet'])) ||
        (sb.category === 'bass' && matchesAnyKeyword(tok, ['bass', '贝斯']));

      if (hit) {
        next[sb.channel] = sb.channel === 0 ? 1.0 : 0.78;
        matchedAny = true;
        break;
      }
    }
  }

  if (!matchedAny) {
    next[0] = 1.0;
    if (tokens.some((t) => matchesAnyKeyword(t, ['string', '弦乐']))) next[1] = 0.76;
    if (tokens.some((t) => matchesAnyKeyword(t, ['erhu', '二胡']))) next[2] = 0.85;
    if (tokens.some((t) => matchesAnyKeyword(t, ['guzheng', '古筝', 'harp']))) next[3] = 0.78;
    if (tokens.some((t) => matchesAnyKeyword(t, ['clarinet', '单簧管', 'flute']))) next[4] = 0.72;
  } else if ((next[0] ?? 0) < 0.1 && soundbanks.some((sb) => sb.channel === 0)) {
    next[0] = 0.88;
  }

  return next;
}

export const QuickHumOverlay: React.FC<QuickHumOverlayProps> = ({
  open,
  wsState,
  hummingStatus,
  audioStatus,
  lastWsError,
  onHummingAction,
  onTranscriptionReady,
  onPieceReady,
  onOpenSettingsUnderLid,
  onClose,
}) => {
  const { locale, t } = useI18n();

  const [phase, setPhase] = useState<QuickHumPhase>('recording');
  const [localElapsedSec, setLocalElapsedSec] = useState(0);
  const [transcription, setTranscription] = useState<HummingTranscription | null>(null);
  const [readyTitle, setReadyTitle] = useState('');
  const [readyPiece, setReadyPiece] = useState<ConcertPiece | null>(null);
  const [exportingAudio, setExportingAudio] = useState(false);
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  const wavInputRef = useRef<HTMLInputElement | null>(null);
  const baselineErrorSeqRef = useRef<number>(lastWsError?.seq ?? 0);
  const prevCaptureIdRef = useRef<string | undefined>(undefined);
  const pipelineStartedRef = useRef(false);
  const autoStoppedRef = useRef(false);
  const stopTimeoutRef = useRef<number | null>(null);
  const readyDismissTimerRef = useRef<number | null>(null);

  const clearAuxTimers = useCallback(() => {
    if (stopTimeoutRef.current !== null) {
      window.clearTimeout(stopTimeoutRef.current);
      stopTimeoutRef.current = null;
    }
    if (readyDismissTimerRef.current !== null) {
      window.clearTimeout(readyDismissTimerRef.current);
      readyDismissTimerRef.current = null;
    }
  }, []);

  const startFreshCapture = useCallback(() => {
    clearAuxTimers();
    pipelineStartedRef.current = false;
    autoStoppedRef.current = false;
    baselineErrorSeqRef.current = lastWsError?.seq ?? 0;
    prevCaptureIdRef.current = hummingStatus?.captureId;
    setPhase('recording');
    setLocalElapsedSec(0);
    setTranscription(null);
    setReadyTitle('');
    setReadyPiece(null);
    setExportingAudio(false);
    setError(null);
    onHummingAction('start');
  }, [clearAuxTimers, hummingStatus?.captureId, lastWsError?.seq, onHummingAction]);

  // Start Rust mic capture immediately when overlay opens
  useEffect(() => {
    if (!open) {
      clearAuxTimers();
      return;
    }
    startFreshCapture();
    return () => {
      clearAuxTimers();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  // Smooth elapsed timer while recording
  useEffect(() => {
    if (!open || phase !== 'recording') return;
    const startedAt = performance.now();
    const timer = window.setInterval(() => {
      const elapsed = (performance.now() - startedAt) / 1000;
      setLocalElapsedSec(elapsed);
    }, 100);
    return () => window.clearInterval(timer);
  }, [open, phase]);

  const runPipeline = useCallback(
    async (source: { captureId?: string; file?: File }) => {
      if (pipelineStartedRef.current) return;
      pipelineStartedRef.current = true;
      clearAuxTimers();
      setError(null);
      setPhase('transcribing');

      try {
        const resultTranscription = await unstrungApi.transcribeHumming(source);
        setTranscription(resultTranscription);
        onTranscriptionReady(resultTranscription);
        setPhase('arranging');

        const prompt =
          locale === 'zh-CN'
            ? '音乐厅多乐器协奏编配，保留清晰主旋律与层次和声'
            : 'Concert multi-instrument arrangement with clear melody and expressive harmony';

        const storyboard = await unstrungApi.generateStoryboard({
          transcription: resultTranscription,
          prompt,
          locale,
        });

        const recommendedGains = recommendGainsFromStoryboard(
          storyboard.plan,
          audioStatus?.soundbanks ?? [],
        );
        const pieceTitle =
          locale === 'en-US' && storyboard.piece.titleEn
            ? storyboard.piece.titleEn
            : storyboard.piece.title || storyboard.plan.title;

        setReadyTitle(pieceTitle);
        setReadyPiece(storyboard.piece);
        setPhase('ready');
        onPieceReady(storyboard.piece, recommendedGains);

        readyDismissTimerRef.current = window.setTimeout(() => {
          onClose();
        }, 7000);
      } catch (err) {
        setError(extractErrorMessage(err));
        setPhase('error');
      }
    },
    [
      audioStatus?.soundbanks,
      clearAuxTimers,
      locale,
      onClose,
      onPieceReady,
      onTranscriptionReady,
    ],
  );

  const triggerStopAndArrange = useCallback(() => {
    if (phase !== 'recording' || autoStoppedRef.current) return;
    if (wsState !== 'connected') {
      setError({
        code: 'BACKEND_UNREACHABLE',
        message: t.errors.BACKEND_UNREACHABLE.title,
        actionHint: t.errors.BACKEND_UNREACHABLE.defaultHint,
      });
      setPhase('error');
      return;
    }
    autoStoppedRef.current = true;
    prevCaptureIdRef.current = hummingStatus?.captureId;
    setPhase('stopping');
    onHummingAction('stop');

    stopTimeoutRef.current = window.setTimeout(() => {
      stopTimeoutRef.current = null;
      setError({
        code: 'MIC_UNAVAILABLE',
        message: t.quickHum.captureTimeoutErr,
      });
      setPhase('error');
    }, 4500);
  }, [
    hummingStatus?.captureId,
    onHummingAction,
    phase,
    t.errors.BACKEND_UNREACHABLE.defaultHint,
    t.errors.BACKEND_UNREACHABLE.title,
    t.quickHum.captureTimeoutErr,
    wsState,
  ]);

  // Listen for finalized captureId from Rust HummingStatus
  useEffect(() => {
    if (!open || phase !== 'stopping' || !hummingStatus) return;
    if (
      !hummingStatus.recording &&
      hummingStatus.captureId &&
      hummingStatus.captureId !== prevCaptureIdRef.current
    ) {
      void runPipeline({ captureId: hummingStatus.captureId });
    }
  }, [hummingStatus, open, phase, runPipeline]);

  // Surface real WS mic/audio errors immediately without faking anything
  useEffect(() => {
    if (!open || !lastWsError) return;
    if (lastWsError.seq <= baselineErrorSeqRef.current) return;
    if (phase !== 'recording' && phase !== 'stopping') return;
    const code = lastWsError.error.code;
    if (
      code === 'MIC_UNAVAILABLE' ||
      code === 'AUDIO_DEVICE_ERROR' ||
      code === 'STORAGE_ERROR' ||
      code === 'CONFIG_ERROR'
    ) {
      clearAuxTimers();
      setError(lastWsError.error);
      setPhase('error');
    }
  }, [clearAuxTimers, lastWsError, open, phase]);

  const handleExportReadyAudio = async () => {
    if (!readyPiece) return;
    if (readyDismissTimerRef.current !== null) {
      window.clearTimeout(readyDismissTimerRef.current);
      readyDismissTimerRef.current = null;
    }
    setExportingAudio(true);
    setError(null);
    try {
      await unstrungApi.downloadPieceAudio(readyPiece.id, readyTitle || readyPiece.title, 'm4a');
    } catch (err) {
      setError(extractErrorMessage(err));
      setPhase('error');
    } finally {
      setExportingAudio(false);
    }
  };

  const effectiveDurationSec =
    phase === 'recording'
      ? Math.max(
          hummingStatus?.recording ? hummingStatus.durationSec : 0,
          localElapsedSec,
        )
      : hummingStatus?.durationSec ?? localElapsedSec;

  // Auto-trigger arrange at 12.0s
  useEffect(() => {
    if (open && phase === 'recording' && effectiveDurationSec >= AUTO_ARRANGE_SEC) {
      triggerStopAndArrange();
    }
  }, [effectiveDurationSec, open, phase, triggerStopAndArrange]);

  if (!open) return null;

  const rmsNorm = Math.min(1, Math.max(0, (hummingStatus?.rms ?? 0) * 4.2));
  const pitchHz = hummingStatus?.pitchHz ?? 0;
  const durationProgress = Math.min(100, Math.round((effectiveDurationSec / 10.0) * 100));

  const handleCancel = () => {
    clearAuxTimers();
    if (phase === 'recording' || phase === 'stopping') {
      onHummingAction('discard');
    }
    onClose();
  };

  const handleWavUpload = (file: File) => {
    clearAuxTimers();
    if (phase === 'recording' || phase === 'stopping') {
      onHummingAction('discard');
    }
    pipelineStartedRef.current = false;
    void runPipeline({ file });
  };

  return (
    <div className="quick-hum-pill" role="dialog" aria-label={t.quickHum.title}>
      <input
        ref={wavInputRef}
        type="file"
        accept=".wav,audio/wav"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) handleWavUpload(file);
          e.target.value = '';
        }}
      />

      {phase === 'recording' && (
        <div className="quick-hum-pill__content">
          <div className="quick-hum-pill__head">
            <div className="quick-hum-pill__status">
              <span className="quick-hum-rec-dot" />
              <strong>{t.quickHum.listening}</strong>
              <span className="quick-hum-timer">
                {effectiveDurationSec.toFixed(1)}s / 10s
              </span>
              {pitchHz > 20 && (
                <span className="quick-hum-pitch">{pitchHz.toFixed(0)} Hz</span>
              )}
            </div>

            <div className="quick-hum-rms" aria-hidden="true">
              {RMS_BAR_WEIGHTS.map((w, idx) => (
                <span
                  key={idx}
                  className="quick-hum-rms__bar"
                  style={{
                    height: `${Math.max(16, Math.round(rmsNorm * w * 100))}%`,
                    opacity: rmsNorm > 0.03 ? 0.95 : 0.35,
                  }}
                />
              ))}
            </div>
          </div>

          <div className="quick-hum-progress">
            <div
              className="quick-hum-progress__fill"
              style={{ width: `${durationProgress}%` }}
            />
          </div>

          <div className="quick-hum-pill__actions">
            <span className="quick-hum-hint">{t.quickHum.minHint}</span>
            <div className="quick-hum-btns">
              <button
                type="button"
                className="btn btn--xs btn--accent"
                disabled={effectiveDurationSec < MIN_ARRANGE_SEC}
                onClick={triggerStopAndArrange}
              >
                <Square size={11} />
                <span>{t.quickHum.finishBtn}</span>
              </button>
              <button
                type="button"
                className="btn btn--xs"
                onClick={() => wavInputRef.current?.click()}
              >
                <Upload size={11} />
                <span>{t.quickHum.uploadWavBtn}</span>
              </button>
              <button type="button" className="btn btn--xs btn--ghost" onClick={handleCancel}>
                {t.common.cancel}
              </button>
            </div>
          </div>
        </div>
      )}

      {(phase === 'stopping' || phase === 'transcribing' || phase === 'arranging') && (
        <div className="quick-hum-pill__busy">
          <Loader2 size={16} className="spin text-accent" />
          <div className="quick-hum-busy-text">
            <strong>
              {phase === 'stopping'
                ? t.quickHum.stoppingStatus
                : phase === 'transcribing'
                  ? t.quickHum.transcribingStatus
                  : t.quickHum.arrangingStatus}
            </strong>
            {transcription && (
              <span className="quick-hum-stats">
                {transcription.notes.length} {t.quickHum.notesUnit} ·{' '}
                {Math.round(transcription.estimatedBpm)} BPM ·{' '}
                {formatKeySignature(transcription.keyTonicPc, transcription.isMinor)}
              </span>
            )}
          </div>
          <button type="button" className="btn btn--xs btn--ghost" onClick={handleCancel}>
            <X size={13} />
          </button>
        </div>
      )}

      {phase === 'ready' && (
        <div className="quick-hum-pill__ready">
          <CheckCircle2 size={16} className="text-ok" />
          <Sparkles size={14} className="text-accent" />
          <strong>
            {locale === 'zh-CN' && !readyTitle.startsWith('《')
              ? `《${readyTitle}》`
              : readyTitle}{' '}
            {t.quickHum.readySuffix}
          </strong>
          {readyPiece && (
            <button
              type="button"
              className="btn btn--xs btn--accent"
              disabled={exportingAudio}
              onClick={() => void handleExportReadyAudio()}
            >
              {exportingAudio ? (
                <Loader2 size={11} className="spin" />
              ) : (
                <Download size={11} />
              )}
              <span>
                {exportingAudio ? t.common.renderingAudio : t.common.saveAudioForFriends}
              </span>
            </button>
          )}
          <button
            type="button"
            className="btn btn--xs btn--ghost"
            onClick={onClose}
            aria-label={t.common.close}
          >
            <X size={13} />
          </button>
        </div>
      )}

      {phase === 'error' && error && (
        <div className="quick-hum-pill__error">
          <ApiErrorAlert
            error={error}
            onOpenSettings={() => {
              onClose();
              onOpenSettingsUnderLid();
            }}
          />
          <div className="quick-hum-btns">
            <button
              type="button"
              className="btn btn--xs btn--accent"
              onClick={startFreshCapture}
            >
              <Mic size={11} />
              <span>{t.quickHum.retryBtn}</span>
            </button>
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => wavInputRef.current?.click()}
            >
              <Upload size={11} />
              <span>{t.quickHum.uploadWavBtn}</span>
            </button>
            <button
              type="button"
              className="btn btn--xs"
              onClick={() => {
                onClose();
                onOpenSettingsUnderLid();
              }}
            >
              <Settings size={11} />
              <span>{t.common.openSettings}</span>
            </button>
            <button type="button" className="btn btn--xs btn--ghost" onClick={handleCancel}>
              {t.common.cancel}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
