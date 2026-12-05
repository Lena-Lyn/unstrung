import React, { useEffect, useRef, useState } from 'react';
import { Download, Loader2, Mic, Play, Sparkles, Square, Trash2, Upload } from 'lucide-react';
import { unstrungApi } from '../api/client';
import { useI18n } from '../i18n';
import type {
  ApiErrorPayload,
  AudioExportFormat,
  ConcertPiece,
  HummingAction,
  HummingCaptureStatus,
  HummingTranscription,
  StoryboardResult,
  StyleFingerprint,
} from '../types/protocol';
import { extractErrorMessage, formatKeySignature } from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

interface HummingStudioDrawerProps {
  hummingStatus: HummingCaptureStatus | null;
  lastTranscription: HummingTranscription | null;
  onTranscriptionReady: (t: HummingTranscription) => void;
  onHummingAction: (action: HummingAction) => void;
  onLoadPieceOntoStage: (piece: ConcertPiece) => void;
  onOpenSettings: () => void;
}

export const HummingStudioDrawer: React.FC<HummingStudioDrawerProps> = ({
  hummingStatus,
  lastTranscription,
  onTranscriptionReady,
  onHummingAction,
  onLoadPieceOntoStage,
  onOpenSettings,
}) => {
  const { locale, t } = useI18n();

  const [selectedWav, setSelectedWav] = useState<File | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  const [styles, setStyles] = useState<StyleFingerprint[]>([]);
  const [selectedStyleId, setSelectedStyleId] = useState<string>('');
  const [prompt, setPrompt] = useState('');
  const [pieceTitle, setPieceTitle] = useState('');
  const [generating, setGenerating] = useState(false);
  const [storyboard, setStoryboard] = useState<StoryboardResult | null>(null);
  const [exportingFormat, setExportingFormat] = useState<AudioExportFormat | null>(null);

  const wavInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    unstrungApi
      .listStyles()
      .then(setStyles)
      .catch(() => setStyles([]));
  }, []);

  const handleTranscribe = async (fileOverride?: File) => {
    setTranscribing(true);
    setError(null);
    try {
      const result = await unstrungApi.transcribeHumming(
        fileOverride
          ? { file: fileOverride }
          : selectedWav
            ? { file: selectedWav }
            : { captureId: hummingStatus?.captureId },
      );
      onTranscriptionReady(result);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setTranscribing(false);
    }
  };

  const handleGenerateStoryboard = async () => {
    if (!lastTranscription) return;
    setGenerating(true);
    setError(null);
    try {
      const result = await unstrungApi.generateStoryboard({
        transcription: lastTranscription,
        prompt: prompt.trim() || 'Chamber concert arrangement with clear melodic voicing',
        styleId: selectedStyleId || null,
        locale,
        title: pieceTitle.trim() || undefined,
      });
      setStoryboard(result);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setGenerating(false);
    }
  };

  const handleExportStoryboardAudio = async (format: AudioExportFormat) => {
    if (!storyboard) return;
    setExportingFormat(format);
    setError(null);
    try {
      const exportTitle =
        locale === 'en-US' && storyboard.piece.titleEn
          ? storyboard.piece.titleEn
          : storyboard.piece.title || storyboard.plan.title;
      await unstrungApi.downloadPieceAudio(storyboard.piece.id, exportTitle, format);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setExportingFormat(null);
    }
  };

  const durationPct = Math.min(
    100,
    Math.round(((hummingStatus?.durationSec ?? 0) / 16.0) * 100),
  );
  const rmsPct = Math.min(100, Math.round((hummingStatus?.rms ?? 0) * 350));

  const minMidi =
    lastTranscription && lastTranscription.notes.length > 0
      ? Math.min(...lastTranscription.notes.map((n) => n.midi)) - 2
      : 48;
  const maxMidi =
    lastTranscription && lastTranscription.notes.length > 0
      ? Math.max(...lastTranscription.notes.map((n) => n.midi)) + 2
      : 76;
  const midiSpan = Math.max(12, maxMidi - minMidi);
  const rollDuration = Math.max(1, lastTranscription?.durationSec ?? 8);

  return (
    <div className="drawer-content">
      {error && <ApiErrorAlert error={error} onOpenSettings={onOpenSettings} />}

      {/* Step 1: Capture or WAV Upload */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.humming.captureTitle}</h4>
        </div>
        <div className="muted-note">{t.humming.windowHint}</div>

        <div className="action-row">
          {!hummingStatus?.recording ? (
            <button
              type="button"
              className="btn btn--sm btn--accent"
              onClick={() => onHummingAction('start')}
            >
              <Mic size={13} />
              <span>{t.humming.startMic}</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn btn--sm btn--danger"
              onClick={() => onHummingAction('stop')}
            >
              <Square size={13} />
              <span>{t.humming.stopMic}</span>
            </button>
          )}
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => {
              setSelectedWav(null);
              onHummingAction('discard');
            }}
          >
            <Trash2 size={13} />
            <span>{t.humming.discardMic}</span>
          </button>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => wavInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>{t.humming.uploadWav}</span>
          </button>
          <input
            ref={wavInputRef}
            type="file"
            accept=".wav,audio/wav"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                setSelectedWav(file);
                void handleTranscribe(file);
              }
              e.target.value = '';
            }}
          />
        </div>

        <div className="meter-grid">
          <div className="meter-item">
            <span>
              {t.humming.durationLabel}: {(hummingStatus?.durationSec ?? 0).toFixed(1)}
              {t.common.secondsShort}
            </span>
            <div className="progress-track">
              <div className="progress-track__fill" style={{ width: `${durationPct}%` }} />
              <div className="progress-track__marker" style={{ left: '25%' }} title="4s min" />
            </div>
          </div>
          <div className="meter-item">
            <span>
              {t.humming.rmsLabel}: {(hummingStatus?.rms ?? 0).toFixed(3)} · {t.humming.pitchLabel}:{' '}
              {hummingStatus?.pitchHz ? `${hummingStatus.pitchHz.toFixed(1)} Hz` : '--'}
            </span>
            <div className="progress-track">
              <div
                className="progress-track__fill progress-track__fill--cyan"
                style={{ width: `${rmsPct}%` }}
              />
            </div>
          </div>
        </div>

        <div className="action-row">
          {selectedWav && <span className="badge">{selectedWav.name}</span>}
          <button
            type="button"
            className="btn btn--sm btn--accent"
            disabled={transcribing || hummingStatus?.recording}
            onClick={() => void handleTranscribe()}
          >
            <Sparkles size={13} />
            <span>{transcribing ? t.common.loading : t.humming.transcribeBtn}</span>
          </button>
        </div>
      </section>

      {/* Step 2: Transcription Preview */}
      {lastTranscription && (
        <section className="panel-section">
          <div className="panel-section__head">
            <h4>{t.humming.transcriptionTitle}</h4>
          </div>

          <div className="stat-grid">
            <div className="stat-box">
              <span className="stat-box__label">{t.humming.backendUsed}</span>
              <strong>{lastTranscription.backend}</strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.humming.detectedBpm}</span>
              <strong>{Math.round(lastTranscription.estimatedBpm)}</strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.humming.detectedKey}</span>
              <strong>
                {formatKeySignature(lastTranscription.keyTonicPc, lastTranscription.isMinor)}
              </strong>
            </div>
            <div className="stat-box">
              <span className="stat-box__label">{t.humming.noteCount}</span>
              <strong>{lastTranscription.notes.length}</strong>
            </div>
          </div>

          <div className="piano-roll-box">
            <div className="muted-inline">{t.humming.pianoRollTitle}</div>
            <svg viewBox="0 0 400 110" className="piano-roll-svg">
              <rect x="0" y="0" width="400" height="110" fill="#0d111a" rx="4" />
              {lastTranscription.notes.map((n, idx) => {
                const x = (n.startSec / rollDuration) * 392 + 4;
                const w = Math.max(3, ((n.endSec - n.startSec) / rollDuration) * 392);
                const yNorm = (n.midi - minMidi) / midiSpan;
                const y = 98 - yNorm * 88;
                return (
                  <rect
                    key={idx}
                    x={x}
                    y={y}
                    width={w}
                    height={5}
                    rx={1.5}
                    fill="#5cb8ff"
                    opacity={0.45 + (n.velocity / 127) * 0.55}
                  />
                );
              })}
            </svg>
          </div>
        </section>
      )}

      {/* Step 3: Multi-Instrument Storyboard Composer */}
      <section className="panel-section">
        <div className="panel-section__head">
          <h4>{t.humming.storyboardTitle}</h4>
        </div>

        <label className="field-label">
          <span>{t.humming.pieceTitleLabel}</span>
          <input
            type="text"
            className="input input--sm"
            placeholder={t.humming.pieceTitlePlaceholder}
            value={pieceTitle}
            onChange={(e) => setPieceTitle(e.target.value)}
          />
        </label>

        <label className="field-label">
          <span>{t.humming.styleFingerprintLabel}</span>
          <select
            className="select select--sm"
            value={selectedStyleId}
            onChange={(e) => setSelectedStyleId(e.target.value)}
          >
            <option value="">{t.humming.noStyleOption}</option>
            {styles.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name} ({Math.round(s.avgBpm)} BPM)
              </option>
            ))}
          </select>
        </label>

        <label className="field-label">
          <span>{t.humming.promptLabel}</span>
          <textarea
            className="textarea"
            rows={2}
            placeholder={t.humming.promptPlaceholder}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
          />
        </label>

        <button
          type="button"
          className="btn btn--sm btn--accent"
          disabled={!lastTranscription || generating}
          onClick={() => void handleGenerateStoryboard()}
        >
          <Sparkles size={13} />
          <span>{generating ? t.common.loading : t.humming.generateStoryboard}</span>
        </button>

        {storyboard && (
          <div className="storyboard-result">
            <div className="panel-section__head">
              <strong>
                {storyboard.plan.title} ({Math.round(storyboard.plan.bpm)} BPM ·{' '}
                {storyboard.plan.timeSignature})
              </strong>
              <div className="action-row">
                <button
                  type="button"
                  className="btn btn--sm btn--accent"
                  onClick={() => onLoadPieceOntoStage(storyboard.piece)}
                >
                  <Play size={12} />
                  <span>{t.common.loadOntoStage}</span>
                </button>
                <button
                  type="button"
                  className="btn btn--sm btn--accent-outline"
                  disabled={exportingFormat !== null}
                  onClick={() => void handleExportStoryboardAudio('m4a')}
                >
                  {exportingFormat === 'm4a' ? (
                    <Loader2 size={12} className="spin" />
                  ) : (
                    <Download size={12} />
                  )}
                  <span>
                    {exportingFormat === 'm4a'
                      ? t.common.renderingAudio
                      : t.humming.saveAudioForFriends}
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn--sm"
                  disabled={exportingFormat !== null}
                  onClick={() => void handleExportStoryboardAudio('wav')}
                >
                  {exportingFormat === 'wav' ? (
                    <Loader2 size={12} className="spin" />
                  ) : (
                    <Download size={12} />
                  )}
                  <span>
                    {exportingFormat === 'wav'
                      ? t.common.renderingAudio
                      : t.common.exportAudioWav}
                  </span>
                </button>
              </div>
            </div>

            <div className="muted-inline">{t.humming.sectionPlanTitle}</div>
            <div className="timeline-list">
              {storyboard.plan.sections.map((sec, idx) => (
                <div key={idx} className="section-card">
                  <div className="section-card__top">
                    <strong>
                      {sec.name} ({sec.role})
                    </strong>
                    <span className="badge">{t.branches[sec.branch]}</span>
                    <span className="muted-inline">
                      {sec.bars} {t.humming.barsUnit}
                    </span>
                  </div>
                  <div className="energy-bar-wrap">
                    <span>
                      {t.humming.energyLabel}: {Math.round(sec.energy * 100)}%
                    </span>
                    <div className="energy-bar">
                      <div
                        className="energy-bar__fill"
                        style={{ width: `${Math.round(sec.energy * 100)}%` }}
                      />
                    </div>
                  </div>
                  <div className="section-card__details">
                    <div>
                      {t.humming.instrumentsLabel}: {sec.instruments.join(', ')}
                    </div>
                    <div>{sec.chordProgression.join(' → ')}</div>
                    <div className="muted-inline">{sec.arrangementNote}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
