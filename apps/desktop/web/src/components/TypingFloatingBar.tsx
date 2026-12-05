import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Download, Keyboard, Loader2, Sparkles, VolumeX } from 'lucide-react';
import { unstrungApi, unstrungWs } from '../api/client';
import { useI18n } from '../i18n';
import type {
  ApiErrorPayload,
  ConcertPiece,
  ConductorConfig,
  ConductorTelemetry,
  KeyKind,
  MeasureScore,
  TypingSubMode,
} from '../types/protocol';
import { extractErrorMessage } from '../utils/musicFormat';

interface TypingFloatingBarProps {
  activePiece: ConcertPiece | null;
  config: ConductorConfig;
  telemetry: ConductorTelemetry | null;
  llmConfigured: boolean;
  onChangeSubMode: (subMode: TypingSubMode) => void;
  onMuteNow: () => void;
  onRepertoireChanged?: () => void;
  onError: (err: ApiErrorPayload) => void;
}

const TYPING_SUB_MODES: TypingSubMode[] = [
  'score_follow',
  'semantic_variation',
  'llm_compose',
];

const PUNCT_END_RE = /[，。？！,.?!]\s*$/;

function classifyTypingKeyKind(key: string): KeyKind {
  if (key === ' ') return 'space';
  if (key === 'Enter') return 'enter';
  if (key === 'Backspace') return 'backspace';
  if (key === ',' || key === '，') return 'punct_comma';
  if (key === '.' || key === '。') return 'punct_period';
  if (key === '?' || key === '？') return 'punct_question';
  if (key === '!' || key === '！') return 'punct_exclaim';
  return 'char';
}

export const TypingFloatingBar: React.FC<TypingFloatingBarProps> = ({
  activePiece,
  config,
  telemetry,
  llmConfigured,
  onChangeSubMode,
  onMuteNow,
  onRepertoireChanged,
  onError,
}) => {
  const { locale, t } = useI18n();
  const [text, setText] = useState('');
  const [isComposing, setIsComposing] = useState(false);
  const [llmBusy, setLlmBusy] = useState(false);
  const [exportingAudio, setExportingAudio] = useState(false);
  const [lastMoodBadge, setLastMoodBadge] = useState<string | null>(null);
  const [composedSession, setComposedSession] = useState<{
    pieceId: string;
    measures: MeasureScore[];
    moodLabel: string;
    model: string;
    promptText: string;
    savedPiece: ConcertPiece | null;
  } | null>(null);

  const isComposingRef = useRef(false);
  const downTimesRef = useRef<Map<string, number>>(new Map());
  const pauseTimerRef = useRef<number | null>(null);
  const lastComposedTextRef = useRef('');
  const composeInFlightRef = useRef(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activePieceRef = useRef(activePiece);
  activePieceRef.current = activePiece;
  const telemetryRef = useRef(telemetry);
  telemetryRef.current = telemetry;
  const configRef = useRef(config);
  configRef.current = config;
  const llmConfiguredRef = useRef(llmConfigured);
  llmConfiguredRef.current = llmConfigured;

  const clearPauseTimer = useCallback(() => {
    if (pauseTimerRef.current !== null) {
      window.clearTimeout(pauseTimerRef.current);
      pauseTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearPauseTimer();
    };
  }, [clearPauseTimer]);

  useEffect(() => {
    setComposedSession((prev) =>
      prev && activePiece?.id === prev.pieceId ? prev : null,
    );
  }, [activePiece?.id]);

  const runLlmCompose = useCallback(
    async (rawText: string, manualTrigger: boolean) => {
      const piece = activePieceRef.current;
      const trimmed = rawText.trim();
      if (!piece || !trimmed) return;
      if (!llmConfiguredRef.current) {
        if (manualTrigger) {
          onError({
            code: 'PROVIDER_NOT_CONFIGURED',
            message: t.errors.PROVIDER_NOT_CONFIGURED.title,
            actionHint: t.errors.PROVIDER_NOT_CONFIGURED.defaultHint,
          });
        }
        return;
      }
      if (!manualTrigger && trimmed === lastComposedTextRef.current) return;
      if (composeInFlightRef.current) return;

      // Extract newest trailing text delta or recent 220 chars so incremental composition stays focused
      let promptSlice = trimmed;
      if (
        !manualTrigger &&
        lastComposedTextRef.current &&
        trimmed.startsWith(lastComposedTextRef.current)
      ) {
        const delta = trimmed.slice(lastComposedTextRef.current.length).trim();
        if (!delta) return;
        promptSlice = delta;
      } else if (trimmed.length > 220) {
        promptSlice = trimmed.slice(-220);
      }

      composeInFlightRef.current = true;
      setLlmBusy(true);
      lastComposedTextRef.current = trimmed;

      const cursor = telemetryRef.current?.measureIndex ?? 0;
      try {
        const res = await unstrungApi.composeFromText({
          pieceId: piece.id,
          text: promptSlice,
          homeTonicPc: piece.homeTonicPc,
          isMinorMode: piece.isMinorMode,
          baseBpm: piece.baseBpm,
          measureCount: 2,
          startingMeasureIndex: cursor,
          recentMeasures: piece.measures.slice(Math.max(0, cursor - 2), cursor + 1),
          cursorMeasure: cursor,
          locale,
        });
        unstrungWs.appendComposedMeasures({
          pieceId: piece.id,
          measures: res.measures,
          recommendedBranch: res.recommendedBranch,
          instrumentBlend: res.instrumentBlend,
          moodLabel: res.moodLabel,
        });
        setLastMoodBadge(`+${res.measures.length} · ${res.moodLabel || res.recommendedBranch}`);
        setComposedSession((prev) => ({
          pieceId: piece.id,
          measures:
            prev && prev.pieceId === piece.id
              ? [...prev.measures, ...res.measures]
              : [...res.measures],
          moodLabel: res.moodLabel,
          model: res.model,
          promptText: trimmed,
          savedPiece: null,
        }));
      } catch (err) {
        if (manualTrigger) {
          onError(extractErrorMessage(err));
        }
      } finally {
        composeInFlightRef.current = false;
        setLlmBusy(false);
      }
    },
    [locale, onError, t.errors.PROVIDER_NOT_CONFIGURED],
  );

  const scheduleAutoCompose = useCallback(
    (currentText: string) => {
      clearPauseTimer();
      const subMode = configRef.current.typingSubMode;
      if (subMode !== 'semantic_variation' && subMode !== 'llm_compose') return;
      if (!llmConfiguredRef.current || !activePieceRef.current) return;
      if (isComposingRef.current) return;

      const trimmed = currentText.trim();
      if (!trimmed || trimmed === lastComposedTextRef.current) return;

      if (PUNCT_END_RE.test(currentText)) {
        void runLlmCompose(currentText, false);
        return;
      }

      pauseTimerRef.current = window.setTimeout(() => {
        pauseTimerRef.current = null;
        if (!isComposingRef.current) {
          void runLlmCompose(currentText, false);
        }
      }, 650);
    },
    [clearPauseTimer, runLlmCompose],
  );

  const handleTextChange = (nextText: string) => {
    setText(nextText);
    if (!isComposingRef.current) {
      scheduleAutoCompose(nextText);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      clearPauseTimer();
      onMuteNow();
      return;
    }

    if (e.repeat) return;
    const code = e.code || e.key;
    const now = performance.now();
    downTimesRef.current.set(code, now);

    unstrungWs.sendRawKey({
      action: 'down',
      code,
      timestampMs: now,
      keyKind: classifyTypingKeyKind(e.key),
      dwellMs: 0,
    });
  };

  const handleKeyUp = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape') return;
    const code = e.code || e.key;
    const now = performance.now();
    const downAt = downTimesRef.current.get(code);
    downTimesRef.current.delete(code);
    const dwellMs = downAt !== undefined ? Math.max(1, now - downAt) : 1;

    unstrungWs.sendRawKey({
      action: 'up',
      code,
      timestampMs: now,
      keyKind: classifyTypingKeyKind(e.key),
      dwellMs,
    });
  };

  const handleCompositionStart = () => {
    isComposingRef.current = true;
    setIsComposing(true);
    clearPauseTimer();
  };

  const handleCompositionEnd = (e: React.CompositionEvent<HTMLTextAreaElement>) => {
    isComposingRef.current = false;
    setIsComposing(false);
    const latest = e.currentTarget.value;
    setText(latest);
    scheduleAutoCompose(latest);
  };

  const handleExportComposedAudio = async () => {
    if (!activePiece || !composedSession || composedSession.measures.length === 0) return;
    setExportingAudio(true);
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
      onError(extractErrorMessage(err));
    } finally {
      setExportingAudio(false);
    }
  };

  const autoComposeEnabled =
    (config.typingSubMode === 'semantic_variation' || config.typingSubMode === 'llm_compose') &&
    llmConfigured;

  return (
    <div className="typing-floating-bar" role="region" aria-label={t.typingBar.title}>
      <div className="typing-floating-bar__head">
        <div className="typing-floating-bar__title">
          <Keyboard size={13} className="text-accent" />
          <strong>{t.typingBar.title}</strong>
          <div className="segmented segmented--compact">
            {TYPING_SUB_MODES.map((sm) => (
              <button
                key={sm}
                type="button"
                className={`segmented__btn ${config.typingSubMode === sm ? 'is-active' : ''}`}
                onClick={() => onChangeSubMode(sm)}
              >
                {t.typingSubModes[sm]}
              </button>
            ))}
          </div>
        </div>

        <div className="typing-floating-bar__meta">
          {telemetry && (
            <>
              <span className="perf-chip">
                WPM <strong>{Math.round(telemetry.typing.wpm)}</strong>
              </span>
              <span className="perf-chip">
                {t.feel.typingPhase}: <strong>{telemetry.typing.pausePhase || 'idle'}</strong>
              </span>
              <span className="perf-chip">
                {t.feel.typingAutoBranch}:{' '}
                <strong>{t.branches[telemetry.typing.autoBranch]}</strong>
              </span>
            </>
          )}
          {isComposing && <span className="badge badge--warn">{t.typingBar.imeActive}</span>}
          {llmBusy && <span className="badge badge--ok">{t.typingBar.composingLlm}</span>}
          {!llmBusy && lastMoodBadge && (
            <span className="badge badge--ok">{lastMoodBadge}</span>
          )}
          {!llmBusy && !lastMoodBadge && autoComposeEnabled && (
            <span className="badge badge--subtle">{t.typingBar.autoTriggeredLabel}</span>
          )}
        </div>
      </div>

      <div className="typing-floating-bar__body">
        <textarea
          ref={textareaRef}
          data-unstrung-typing="true"
          className="textarea typing-floating-bar__input"
          rows={2}
          placeholder={t.typingBar.placeholder}
          value={text}
          onChange={(e) => handleTextChange(e.target.value)}
          onKeyDown={handleKeyDown}
          onKeyUp={handleKeyUp}
          onCompositionStart={handleCompositionStart}
          onCompositionEnd={handleCompositionEnd}
        />

        <div className="typing-floating-bar__actions">
          <button
            type="button"
            className="btn btn--xs btn--accent"
            disabled={!activePiece || !text.trim() || llmBusy}
            onClick={() => void runLlmCompose(text, true)}
            title={t.typingBar.dwellHint}
          >
            <Sparkles size={12} />
            <span>{llmBusy ? t.common.loading : t.typingBar.composeNowBtn}</span>
          </button>
          {composedSession && activePiece && (
            <button
              type="button"
              className="btn btn--xs btn--accent-outline"
              disabled={exportingAudio}
              onClick={() => void handleExportComposedAudio()}
            >
              {exportingAudio ? (
                <Loader2 size={12} className="spin" />
              ) : (
                <Download size={12} />
              )}
              <span>
                {exportingAudio ? t.common.renderingAudio : t.typingBar.saveAudioForFriends}
              </span>
            </button>
          )}
          <button
            type="button"
            className="btn btn--xs btn--danger"
            onClick={() => {
              clearPauseTimer();
              onMuteNow();
            }}
          >
            <VolumeX size={12} />
            <span>{t.typingBar.muteBtn}</span>
          </button>
        </div>
      </div>
    </div>
  );
};
