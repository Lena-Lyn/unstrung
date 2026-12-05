import React, { useEffect, useRef, useState } from 'react';
import { Download, Mic2, Music2, Play, Trash2, Upload, Waves } from 'lucide-react';
import { unstrungApi } from '../api/client';
import { useI18n } from '../i18n';
import type {
  ApiErrorPayload,
  AudioSeparationResult,
  ConcertPiece,
  HummingTranscription,
  StyleFingerprint,
  TranscribedNote,
  VocalSynthMode,
  VocalSynthResponse,
} from '../types/protocol';
import {
  downloadBlob,
  extractErrorMessage,
  fileToBase64,
} from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

type LabTab = 'separation' | 'style' | 'vocal';

interface LabDrawerProps {
  lastTranscription: HummingTranscription | null;
  onLoadPieceOntoStage: (piece: ConcertPiece) => void;
  onOpenSettings: () => void;
}

export const LabDrawer: React.FC<LabDrawerProps> = ({
  lastTranscription,
  onLoadPieceOntoStage,
  onOpenSettings,
}) => {
  const { t } = useI18n();
  const [tab, setTab] = useState<LabTab>('separation');
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  // Tab A: Audio Separation
  const [sepFile, setSepFile] = useState<File | null>(null);
  const [sepTitle, setSepTitle] = useState('');
  const [sepRunning, setSepRunning] = useState(false);
  const [sepResult, setSepResult] = useState<AudioSeparationResult | null>(null);
  const sepInputRef = useRef<HTMLInputElement | null>(null);

  // Tab B: MIDI Style Lab
  const [styles, setStyles] = useState<StyleFingerprint[]>([]);
  const [selectedStyle, setSelectedStyle] = useState<StyleFingerprint | null>(null);
  const [styleName, setStyleName] = useState('');
  const [styleFiles, setStyleFiles] = useState<File[]>([]);
  const [styleLearning, setStyleLearning] = useState(false);
  const midiStyleInputRef = useRef<HTMLInputElement | null>(null);

  // Tab C: Vocal Studio
  const [vocalMode, setVocalMode] = useState<VocalSynthMode>('svs');
  const [vocalLyrics, setVocalLyrics] = useState('');
  const [vocalPrompt, setVocalPrompt] = useState('');
  const [vocalBpm, setVocalBpm] = useState(90);
  const [vocalVoiceBank, setVocalVoiceBank] = useState('default');
  const [vocalNotesJson, setVocalNotesJson] = useState('[]');
  const [vocalSourceFile, setVocalSourceFile] = useState<File | null>(null);
  const [vocalRefFile, setVocalRefFile] = useState<File | null>(null);
  const [vocalRunning, setVocalRunning] = useState(false);
  const [vocalResult, setVocalResult] = useState<VocalSynthResponse | null>(null);

  const loadStyles = async () => {
    try {
      const list = await unstrungApi.listStyles();
      setStyles(list);
      if (list.length > 0 && !selectedStyle) {
        setSelectedStyle(list[0]);
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    if (tab === 'style') {
      void loadStyles();
    }
  }, [tab]);

  const handleSeparate = async () => {
    if (!sepFile) return;
    setSepRunning(true);
    setError(null);
    try {
      const res = await unstrungApi.separateAndTranscribeAudio(
        sepFile,
        sepTitle.trim() || undefined,
      );
      setSepResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSepRunning(false);
    }
  };

  const handleLearnStyle = async () => {
    if (styleFiles.length === 0) return;
    setStyleLearning(true);
    setError(null);
    try {
      const learned = await unstrungApi.learnMidiStyle(
        styleName.trim() || styleFiles[0].name.replace(/\.mid$/i, ''),
        styleFiles,
      );
      setStyleName('');
      setStyleFiles([]);
      await loadStyles();
      setSelectedStyle(learned);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setStyleLearning(false);
    }
  };

  const handleDeleteStyle = async (id: string) => {
    setError(null);
    try {
      await unstrungApi.deleteStyle(id);
      if (selectedStyle?.id === id) setSelectedStyle(null);
      await loadStyles();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleSynthesizeVocal = async () => {
    setVocalRunning(true);
    setError(null);
    try {
      let notes: TranscribedNote[] = [];
      if (vocalMode === 'svs') {
        notes = JSON.parse(vocalNotesJson || '[]') as TranscribedNote[];
      }
      const sourceAudioBase64 = vocalSourceFile
        ? await fileToBase64(vocalSourceFile)
        : undefined;
      const referenceVoiceBase64 = vocalRefFile
        ? await fileToBase64(vocalRefFile)
        : undefined;

      const res = await unstrungApi.synthesizeVocal({
        mode: vocalMode,
        lyrics: vocalLyrics,
        prompt: vocalPrompt,
        notes,
        bpm: vocalBpm,
        voiceBank: vocalVoiceBank,
        sourceAudioBase64,
        referenceVoiceBase64,
      });
      setVocalResult(res);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setVocalRunning(false);
    }
  };

  const topHarmonicTransitions = selectedStyle
    ? Object.entries(selectedStyle.harmonicTransitions)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 8)
    : [];

  return (
    <div className="drawer-content">
      <div className="segmented segmented--full">
        <button
          type="button"
          className={`segmented__btn ${tab === 'separation' ? 'is-active' : ''}`}
          onClick={() => setTab('separation')}
        >
          <Waves size={13} />
          <span>{t.lab.tabSeparation}</span>
        </button>
        <button
          type="button"
          className={`segmented__btn ${tab === 'style' ? 'is-active' : ''}`}
          onClick={() => setTab('style')}
        >
          <Music2 size={13} />
          <span>{t.lab.tabStyle}</span>
        </button>
        <button
          type="button"
          className={`segmented__btn ${tab === 'vocal' ? 'is-active' : ''}`}
          onClick={() => setTab('vocal')}
        >
          <Mic2 size={13} />
          <span>{t.lab.tabVocal}</span>
        </button>
      </div>

      {error && <ApiErrorAlert error={error} onOpenSettings={onOpenSettings} />}

      {/* Tab A: Audio Separation */}
      {tab === 'separation' && (
        <section className="panel-section">
          <div className="muted-note">{t.lab.sepDescription}</div>

          <label className="field-label">
            <span>{t.lab.sepFileLabel}</span>
            <div className="action-row">
              <button
                type="button"
                className="btn btn--sm"
                onClick={() => sepInputRef.current?.click()}
              >
                <Upload size={13} />
                <span>{sepFile ? sepFile.name : t.common.upload}</span>
              </button>
              <input
                ref={sepInputRef}
                type="file"
                accept=".mp3,.flac,.wav,audio/*"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) setSepFile(f);
                  e.target.value = '';
                }}
              />
            </div>
          </label>

          <input
            type="text"
            className="input input--sm"
            placeholder={t.lab.sepTitlePlaceholder}
            value={sepTitle}
            onChange={(e) => setSepTitle(e.target.value)}
          />

          <button
            type="button"
            className="btn btn--sm btn--accent"
            disabled={!sepFile || sepRunning}
            onClick={() => void handleSeparate()}
          >
            <span>{sepRunning ? t.common.loading : t.lab.sepRunBtn}</span>
          </button>

          {sepResult && (
            <div className="panel-subcard">
              <div className="panel-section__head">
                <strong>{t.lab.sepResultTitle}</strong>
                <span className="badge">{sepResult.backend}</span>
              </div>
              <div className="stat-grid">
                <div className="stat-box">
                  <span className="stat-box__label">{t.humming.detectedBpm}</span>
                  <strong>{Math.round(sepResult.estimatedBpm)}</strong>
                </div>
                <div className="stat-box">
                  <span className="stat-box__label">{t.lab.sepEvents}</span>
                  <strong>{sepResult.actionSequence.events.length}</strong>
                </div>
              </div>
              <div className="tag-list">
                {sepResult.stems.map((stem, idx) => (
                  <span key={idx} className="tag-chip">
                    {stem.name}
                    {stem.role ? ` (${stem.role})` : ''}: {stem.noteCount}
                  </span>
                ))}
              </div>
              <div className="action-row">
                <button
                  type="button"
                  className="btn btn--sm btn--accent"
                  onClick={() => onLoadPieceOntoStage(sepResult.piece)}
                >
                  <Play size={12} />
                  <span>{t.common.loadOntoStage}</span>
                </button>
                <button
                  type="button"
                  className="btn btn--sm"
                  onClick={() => {
                    const blob = new Blob(
                      [JSON.stringify(sepResult.actionSequence, null, 2)],
                      { type: 'application/json' },
                    );
                    downloadBlob(
                      blob,
                      `${sepResult.piece.id || 'separated'}.unstrung-action.json`,
                    );
                  }}
                >
                  <Download size={12} />
                  <span>{t.topbar.exportJson}</span>
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Tab B: MIDI Style Lab */}
      {tab === 'style' && (
        <section className="panel-section">
          <label className="field-label">
            <span>{t.lab.styleNameLabel}</span>
            <input
              type="text"
              className="input input--sm"
              placeholder={t.lab.styleNamePlaceholder}
              value={styleName}
              onChange={(e) => setStyleName(e.target.value)}
            />
          </label>

          <label className="field-label">
            <span>{t.lab.styleFilesLabel}</span>
            <div className="action-row">
              <button
                type="button"
                className="btn btn--sm"
                onClick={() => midiStyleInputRef.current?.click()}
              >
                <Upload size={13} />
                <span>
                  {styleFiles.length > 0
                    ? `${styleFiles.length} .mid`
                    : t.common.upload}
                </span>
              </button>
              <input
                ref={midiStyleInputRef}
                type="file"
                accept=".mid,.midi"
                multiple
                hidden
                onChange={(e) => {
                  const files = e.target.files ? Array.from(e.target.files) : [];
                  setStyleFiles(files);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                className="btn btn--sm btn--accent"
                disabled={styleFiles.length === 0 || styleLearning}
                onClick={() => void handleLearnStyle()}
              >
                <span>{styleLearning ? t.common.loading : t.lab.styleLearnBtn}</span>
              </button>
            </div>
          </label>

          <div className="panel-section__head">
            <h4>{t.lab.styleListTitle}</h4>
            <button type="button" className="btn btn--xs" onClick={() => void loadStyles()}>
              {t.common.refresh}
            </button>
          </div>

          <div className="style-list">
            {styles.map((st) => (
              <div
                key={st.id}
                className={`piece-card ${selectedStyle?.id === st.id ? 'is-active' : ''}`}
              >
                <div className="piece-card__main" onClick={() => setSelectedStyle(st)}>
                  <strong>{st.name}</strong>
                  <div className="piece-card__meta">
                    <span>{Math.round(st.avgBpm)} BPM</span>
                    <span>·</span>
                    <span>{st.sourceFiles.length} MIDI</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn--xs btn--icon"
                  onClick={() => void handleDeleteStyle(st.id)}
                >
                  <Trash2 size={12} />
                </button>
              </div>
            ))}
          </div>

          {selectedStyle && (
            <div className="panel-subcard">
              <div className="stat-grid">
                <div className="stat-box">
                  <span className="stat-box__label">{t.lab.styleAvgBpm}</span>
                  <strong>{selectedStyle.avgBpm.toFixed(1)}</strong>
                </div>
                <div className="stat-box">
                  <span className="stat-box__label">{t.lab.styleSyncopation}</span>
                  <strong>{selectedStyle.syncopationIndex.toFixed(2)}</strong>
                </div>
                <div className="stat-box">
                  <span className="stat-box__label">{t.lab.stylePolyphony}</span>
                  <strong>{selectedStyle.polyphonyDensity.toFixed(2)}</strong>
                </div>
                <div className="stat-box">
                  <span className="stat-box__label">{t.lab.styleRegisters}</span>
                  <strong>
                    [{selectedStyle.leftRegister.join('..')}] / [
                    {selectedStyle.rightRegister.join('..')}]
                  </strong>
                </div>
              </div>

              <div className="muted-inline">{t.lab.styleOnsetChart}</div>
              <div className="mini-bars">
                {selectedStyle.onsetSubdivisionHist.map((v, i) => (
                  <div key={i} className="mini-bars__col" title={`Slot ${i + 1}: ${v.toFixed(2)}`}>
                    <div
                      className="mini-bars__fill"
                      style={{ height: `${Math.min(100, Math.max(4, v * 320))}%` }}
                    />
                  </div>
                ))}
              </div>

              <div className="muted-inline">{t.lab.styleVelocityChart}</div>
              <svg viewBox="0 0 280 70" className="curve-svg">
                <rect x="0" y="0" width="280" height="70" fill="#0d111a" rx="4" />
                <polyline
                  fill="none"
                  stroke="#d4a853"
                  strokeWidth="2.5"
                  points={selectedStyle.phraseVelocityCurve
                    .map((v, i) => {
                      const x = 12 + (i / 7) * 256;
                      const y = 60 - Math.max(0, Math.min(1, v)) * 48;
                      return `${x},${y}`;
                    })
                    .join(' ')}
                />
              </svg>

              <div className="muted-inline">{t.lab.styleHarmonicTrans}</div>
              <div className="tag-list">
                {topHarmonicTransitions.map(([k, val]) => (
                  <span key={k} className="tag-chip">
                    {k}: {(val * 100).toFixed(0)}%
                  </span>
                ))}
              </div>

              <div className="muted-inline">{t.lab.styleVoicings}</div>
              <div className="tag-list">
                {selectedStyle.accompanimentVoicings.slice(0, 6).map((v, idx) => (
                  <span key={idx} className="tag-chip">
                    [{v.join(', ')}]
                  </span>
                ))}
              </div>
              <div className="muted-note">{selectedStyle.summary}</div>
            </div>
          )}
        </section>
      )}

      {/* Tab C: Vocal Studio */}
      {tab === 'vocal' && (
        <section className="panel-section">
          <div className="radio-stack">
            {(['svs', 'svc', 'audio_reference'] as VocalSynthMode[]).map((m) => (
              <label key={m} className={`radio-card ${vocalMode === m ? 'is-active' : ''}`}>
                <input
                  type="radio"
                  name="vocal-mode"
                  checked={vocalMode === m}
                  onChange={() => setVocalMode(m)}
                />
                <span>{t.vocalModes[m]}</span>
              </label>
            ))}
          </div>

          <div className="muted-note">
            {vocalMode === 'svs'
              ? t.lab.vocalDescSvs
              : vocalMode === 'svc'
                ? t.lab.vocalDescSvc
                : t.lab.vocalDescRef}
          </div>

          {vocalMode === 'audio_reference' && (
            <div className="banner banner--warn">{t.lab.vocalNonSymbolicWarn}</div>
          )}

          {vocalMode === 'svs' && (
            <>
              <label className="field-label">
                <span>{t.lab.vocalLyricsLabel}</span>
                <input
                  type="text"
                  className="input input--sm"
                  placeholder={t.lab.vocalLyricsPlaceholder}
                  value={vocalLyrics}
                  onChange={(e) => setVocalLyrics(e.target.value)}
                />
              </label>
              <div className="row-2">
                <label className="field-label">
                  <span>{t.lab.vocalBpmLabel}</span>
                  <input
                    type="number"
                    className="input input--sm"
                    value={vocalBpm}
                    onChange={(e) => setVocalBpm(Number(e.target.value) || 80)}
                  />
                </label>
                <label className="field-label">
                  <span>{t.lab.vocalVoiceBankLabel}</span>
                  <input
                    type="text"
                    className="input input--sm"
                    value={vocalVoiceBank}
                    onChange={(e) => setVocalVoiceBank(e.target.value)}
                  />
                </label>
              </div>
              <div className="action-row">
                <button
                  type="button"
                  className="btn btn--xs"
                  disabled={!lastTranscription}
                  onClick={() => {
                    if (lastTranscription) {
                      setVocalNotesJson(JSON.stringify(lastTranscription.notes, null, 2));
                      setVocalBpm(Math.round(lastTranscription.estimatedBpm));
                    }
                  }}
                >
                  {t.lab.vocalUseHummingNotes}
                </button>
              </div>
              <label className="field-label">
                <span>{t.lab.vocalNotesJsonLabel}</span>
                <textarea
                  className="textarea code-area"
                  rows={4}
                  value={vocalNotesJson}
                  onChange={(e) => setVocalNotesJson(e.target.value)}
                />
              </label>
            </>
          )}

          {vocalMode === 'svc' && (
            <>
              <label className="field-label">
                <span>{t.lab.vocalSourceAudioLabel}</span>
                <input
                  type="file"
                  accept="audio/*"
                  className="input input--sm"
                  onChange={(e) => setVocalSourceFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <label className="field-label">
                <span>{t.lab.vocalRefAudioLabel}</span>
                <input
                  type="file"
                  accept="audio/*"
                  className="input input--sm"
                  onChange={(e) => setVocalRefFile(e.target.files?.[0] ?? null)}
                />
              </label>
            </>
          )}

          {vocalMode === 'audio_reference' && (
            <label className="field-label">
              <span>{t.lab.vocalPromptLabel}</span>
              <textarea
                className="textarea"
                rows={3}
                placeholder={t.lab.vocalPromptPlaceholder}
                value={vocalPrompt}
                onChange={(e) => setVocalPrompt(e.target.value)}
              />
            </label>
          )}

          <button
            type="button"
            className="btn btn--sm btn--accent"
            disabled={vocalRunning}
            onClick={() => void handleSynthesizeVocal()}
          >
            <span>{vocalRunning ? t.common.loading : t.lab.vocalSynthesizeBtn}</span>
          </button>

          {vocalResult && (
            <div className="panel-subcard">
              <div className="panel-section__head">
                <strong>{t.lab.vocalResultTitle}</strong>
                <span
                  className={`badge ${
                    vocalResult.isSymbolicAligned ? 'badge--ok' : 'badge--warn'
                  }`}
                >
                  {vocalResult.isSymbolicAligned
                    ? t.lab.vocalSymbolicBadge
                    : t.lab.vocalNonSymbolicBadge}
                </span>
              </div>
              <div className="muted-inline">
                {vocalResult.backend} · {vocalResult.sampleRate} Hz · {vocalResult.format}
              </div>
              <audio
                controls
                className="audio-player"
                src={`data:audio/${vocalResult.format || 'wav'};base64,${vocalResult.audioBase64}`}
              />
            </div>
          )}
        </section>
      )}
    </div>
  );
};
