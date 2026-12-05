import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Download,
  Edit3,
  History,
  Loader2,
  Play,
  RefreshCw,
  Repeat,
  Search,
  Sparkles,
  Star,
  Trash2,
  Upload,
} from 'lucide-react';
import { unstrungApi } from '../api/client';
import { useI18n } from '../i18n';
import type {
  ApiErrorPayload,
  AudioExportFormat,
  ConcertPiece,
  Difficulty,
  PieceSource,
  PieceSummary,
  PieceVersionMeta,
  SongAnalysis,
  SongSectionAnalysis,
} from '../types/protocol';
import { extractErrorMessage, formatDuration, formatKeySignature } from '../utils/musicFormat';
import { ApiErrorAlert } from './ErrorBanner';

export interface MeasureLoopRange {
  pieceId: string;
  startMeasure: number;
  endMeasure: number;
  sectionName: string;
}

interface RepertoireDrawerProps {
  activePiece: ConcertPiece | null;
  currentMeasureIndex: number;
  loopRange: MeasureLoopRange | null;
  onSelectPiece: (pieceId: string) => void;
  onJumpToMeasure: (measureIndex: number) => void;
  onToggleLoopRange: (range: MeasureLoopRange | null) => void;
  onRepertoireChanged?: () => void;
  onOpenSettings: () => void;
}

const DIFFICULTIES: Difficulty[] = ['beginner', 'intermediate', 'advanced', 'concert'];
const SOURCES: PieceSource[] = [
  'seed',
  'midi_import',
  'audio_separation',
  'humming_storyboard',
  'llm_composed',
  'user_edited',
];

export const RepertoireDrawer: React.FC<RepertoireDrawerProps> = ({
  activePiece,
  currentMeasureIndex,
  loopRange,
  onSelectPiece,
  onJumpToMeasure,
  onToggleLoopRange,
  onRepertoireChanged,
  onOpenSettings,
}) => {
  const { locale, t } = useI18n();

  const [pieces, setPieces] = useState<PieceSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<ApiErrorPayload | null>(null);

  // Filters
  const [query, setQuery] = useState('');
  const [diffFilter, setDiffFilter] = useState<Difficulty | ''>('');
  const [sourceFilter, setSourceFilter] = useState<PieceSource | ''>('');
  const [tagFilter, setTagFilter] = useState('');
  const [favOnly, setFavOnly] = useState(false);

  // Selected piece detail / editing
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState('');
  const [editTags, setEditTags] = useState('');
  const [editDesc, setEditDesc] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  // Versions
  const [versions, setVersions] = useState<PieceVersionMeta[]>([]);
  const [snapshotLabel, setSnapshotLabel] = useState('');

  // Song Analysis Coach
  const [analysis, setAnalysis] = useState<SongAnalysis | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [coachError, setCoachError] = useState<ApiErrorPayload | null>(null);

  // Audio Export
  const [exportingPieceKey, setExportingPieceKey] = useState<string | null>(null);

  const midiInputRef = useRef<HTMLInputElement | null>(null);
  const jsonInputRef = useRef<HTMLInputElement | null>(null);

  const loadPieces = async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await unstrungApi.listRepertoire({
        q: query.trim() || undefined,
        difficulty: diffFilter || undefined,
        source: sourceFilter || undefined,
        tag: tagFilter || undefined,
        favorite: favOnly ? true : undefined,
      });
      setPieces(list);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadPieces();
  }, [diffFilter, sourceFilter, tagFilter, favOnly]);

  const allTags = useMemo(() => {
    const set = new Set<string>();
    for (const p of pieces) {
      for (const tag of p.tags) set.add(tag);
    }
    return Array.from(set).sort();
  }, [pieces]);

  // Load versions and cached analysis when activePiece or locale changes
  useEffect(() => {
    if (!activePiece?.id) {
      setVersions([]);
      setAnalysis(null);
      return;
    }
    let cancelled = false;
    setCoachError(null);

    unstrungApi
      .listPieceVersions(activePiece.id)
      .then((res) => {
        if (!cancelled) setVersions(res);
      })
      .catch(() => {
        if (!cancelled) setVersions([]);
      });

    unstrungApi
      .getSongAnalysis(activePiece.id, locale)
      .then((res) => {
        if (!cancelled) setAnalysis(res);
      })
      .catch(() => {
        if (!cancelled) setAnalysis(null);
      });

    return () => {
      cancelled = true;
    };
  }, [activePiece?.id, locale]);

  const handleImportMidi = async (file: File) => {
    setError(null);
    try {
      const created = await unstrungApi.importMidi(file, file.name.replace(/\.mid$/i, ''));
      await loadPieces();
      onRepertoireChanged?.();
      onSelectPiece(created.id);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleImportJson = async (file: File) => {
    setError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ConcertPiece;
      const created = await unstrungApi.importPieceJson(parsed);
      await loadPieces();
      onRepertoireChanged?.();
      onSelectPiece(created.id);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const startEditing = (piece: PieceSummary) => {
    setEditingId(piece.id);
    setEditTitle(locale === 'en-US' && piece.titleEn ? piece.titleEn : piece.title);
    setEditTags(piece.tags.join(', '));
    setEditDesc(activePiece?.id === piece.id ? activePiece.description : '');
  };

  const handleSaveEdit = async (piece: PieceSummary) => {
    setError(null);
    const parsedTags = editTags
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      await unstrungApi.updatePieceMeta(piece.id, {
        ...(locale === 'en-US' ? { titleEn: editTitle } : { title: editTitle }),
        tags: parsedTags,
        description: editDesc,
      });
      setEditingId(null);
      await loadPieces();
      onRepertoireChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleToggleFavorite = async (piece: PieceSummary) => {
    try {
      await unstrungApi.updatePieceMeta(piece.id, { favorite: !piece.favorite });
      await loadPieces();
      onRepertoireChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await unstrungApi.deletePiece(id);
      setConfirmDeleteId(null);
      await loadPieces();
      onRepertoireChanged?.();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleSaveSnapshot = async () => {
    if (!activePiece) return;
    setError(null);
    try {
      await unstrungApi.savePieceVersion(
        activePiece.id,
        snapshotLabel.trim() || `Snapshot ${versions.length + 1}`,
      );
      setSnapshotLabel('');
      const updated = await unstrungApi.listPieceVersions(activePiece.id);
      setVersions(updated);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleRestoreVersion = async (versionId: string) => {
    if (!activePiece) return;
    setError(null);
    try {
      await unstrungApi.restorePieceVersion(activePiece.id, versionId);
      onSelectPiece(activePiece.id);
      await loadPieces();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleAnalyze = async (force: boolean) => {
    if (!activePiece) return;
    setAnalyzing(true);
    setCoachError(null);
    try {
      const res = await unstrungApi.generateSongAnalysis(activePiece.id, locale, force);
      setAnalysis(res);
    } catch (err) {
      setCoachError(extractErrorMessage(err));
    } finally {
      setAnalyzing(false);
    }
  };

  const handleExportPieceAudio = async (
    pieceId: string,
    title: string,
    format: AudioExportFormat = 'm4a',
  ) => {
    const key = `${pieceId}:${format}`;
    setExportingPieceKey(key);
    setError(null);
    try {
      await unstrungApi.downloadPieceAudio(pieceId, title, format);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setExportingPieceKey((cur) => (cur === key ? null : cur));
    }
  };

  const toggleSectionLoop = (sec: SongSectionAnalysis) => {
    if (!activePiece) return;
    const isSame =
      loopRange &&
      loopRange.pieceId === activePiece.id &&
      loopRange.startMeasure === sec.startMeasure &&
      loopRange.endMeasure === sec.endMeasure;
    if (isSame) {
      onToggleLoopRange(null);
    } else {
      onToggleLoopRange({
        pieceId: activePiece.id,
        startMeasure: sec.startMeasure,
        endMeasure: sec.endMeasure,
        sectionName: sec.name,
      });
      onJumpToMeasure(sec.startMeasure);
    }
  };

  return (
    <div className="drawer-content">
      <div className="drawer-toolbar">
        <div className="search-row">
          <Search size={14} />
          <input
            type="text"
            className="input input--sm"
            placeholder={t.repertoire.searchPlaceholder}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void loadPieces();
            }}
          />
          <button type="button" className="btn btn--sm" onClick={() => void loadPieces()}>
            {t.common.refresh}
          </button>
        </div>

        <div className="filter-row">
          <select
            className="select select--xs"
            value={diffFilter}
            onChange={(e) => setDiffFilter(e.target.value as Difficulty | '')}
          >
            <option value="">{t.repertoire.allDifficulties}</option>
            {DIFFICULTIES.map((d) => (
              <option key={d} value={d}>
                {t.difficulties[d]}
              </option>
            ))}
          </select>

          <select
            className="select select--xs"
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value as PieceSource | '')}
          >
            <option value="">{t.repertoire.allSources}</option>
            {SOURCES.map((s) => (
              <option key={s} value={s}>
                {t.sources[s]}
              </option>
            ))}
          </select>

          <select
            className="select select--xs"
            value={tagFilter}
            onChange={(e) => setTagFilter(e.target.value)}
          >
            <option value="">{t.repertoire.allTags}</option>
            {allTags.map((tag) => (
              <option key={tag} value={tag}>
                #{tag}
              </option>
            ))}
          </select>

          <label className="checkbox-pill">
            <input
              type="checkbox"
              checked={favOnly}
              onChange={(e) => setFavOnly(e.target.checked)}
            />
            <span>{t.repertoire.favoritesOnly}</span>
          </label>
        </div>

        <div className="action-row">
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => midiInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>{t.repertoire.importMidi}</span>
          </button>
          <button
            type="button"
            className="btn btn--sm"
            onClick={() => jsonInputRef.current?.click()}
          >
            <Upload size={13} />
            <span>{t.repertoire.importJson}</span>
          </button>
          <input
            ref={midiInputRef}
            type="file"
            accept=".mid,.midi"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportMidi(f);
              e.target.value = '';
            }}
          />
          <input
            ref={jsonInputRef}
            type="file"
            accept=".json,.unstrung.json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportJson(f);
              e.target.value = '';
            }}
          />
        </div>
      </div>

      {error && <ApiErrorAlert error={error} onOpenSettings={onOpenSettings} />}

      {/* Piece List */}
      <div className="piece-list">
        {loading && <div className="empty-state">{t.common.loading}</div>}
        {!loading && pieces.length === 0 && (
          <div className="empty-state">{t.repertoire.emptyList}</div>
        )}
        {pieces.map((piece) => {
          const isActive = activePiece?.id === piece.id;
          const displayTitle = locale === 'en-US' && piece.titleEn ? piece.titleEn : piece.title;
          const displayComposer =
            locale === 'en-US' && piece.composerEn ? piece.composerEn : piece.composer;
          const isEditing = editingId === piece.id;

          return (
            <div key={piece.id} className={`piece-card ${isActive ? 'is-active' : ''}`}>
              <div className="piece-card__main" onClick={() => onSelectPiece(piece.id)}>
                <div className="piece-card__header">
                  <strong>{displayTitle}</strong>
                  <span className="badge">{t.difficulties[piece.difficulty]}</span>
                </div>
                <div className="piece-card__meta">
                  <span>{displayComposer || t.sources[piece.source]}</span>
                  <span>·</span>
                  <span>{formatKeySignature(piece.homeTonicPc, piece.isMinorMode)}</span>
                  <span>·</span>
                  <span>{Math.round(piece.baseBpm)} BPM</span>
                  <span>·</span>
                  <span>
                    {piece.measureCount} {t.repertoire.measuresUnit} ({formatDuration(piece.durationSec)})
                  </span>
                </div>
                {piece.tags.length > 0 && (
                  <div className="tag-list">
                    {piece.tags.map((tg) => (
                      <span key={tg} className="tag-chip">
                        #{tg}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              <div className="piece-card__actions">
                <button
                  type="button"
                  className="btn btn--xs btn--accent-outline"
                  disabled={exportingPieceKey !== null}
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleExportPieceAudio(piece.id, displayTitle, 'm4a');
                  }}
                  title={t.repertoire.exportAudioTooltip}
                >
                  {exportingPieceKey === `${piece.id}:m4a` ? (
                    <Loader2 size={12} className="spin" />
                  ) : (
                    <Download size={12} />
                  )}
                  <span>
                    {exportingPieceKey === `${piece.id}:m4a`
                      ? t.repertoire.exportingAudioBtn
                      : t.repertoire.exportAudioBtn}
                  </span>
                </button>
                <button
                  type="button"
                  className={`btn btn--xs btn--icon ${piece.favorite ? 'text-accent' : ''}`}
                  onClick={() => void handleToggleFavorite(piece)}
                  title={t.repertoire.favoriteBtn}
                >
                  <Star size={13} fill={piece.favorite ? 'currentColor' : 'none'} />
                </button>
                <button
                  type="button"
                  className="btn btn--xs btn--icon"
                  onClick={() => startEditing(piece)}
                  title={t.common.edit}
                >
                  <Edit3 size={13} />
                </button>
                {confirmDeleteId === piece.id ? (
                  <button
                    type="button"
                    className="btn btn--xs btn--danger"
                    onClick={() => void handleDelete(piece.id)}
                  >
                    {t.common.confirmDelete}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn--xs btn--icon"
                    onClick={() => setConfirmDeleteId(piece.id)}
                    title={t.common.delete}
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </div>

              {isEditing && (
                <div className="piece-card__editor">
                  <input
                    type="text"
                    className="input input--sm"
                    value={editTitle}
                    onChange={(e) => setEditTitle(e.target.value)}
                  />
                  <input
                    type="text"
                    className="input input--sm"
                    placeholder={t.repertoire.tagsPlaceholder}
                    value={editTags}
                    onChange={(e) => setEditTags(e.target.value)}
                  />
                  <input
                    type="text"
                    className="input input--sm"
                    placeholder={t.repertoire.descriptionLabel}
                    value={editDesc}
                    onChange={(e) => setEditDesc(e.target.value)}
                  />
                  <div className="action-row">
                    <button
                      type="button"
                      className="btn btn--xs btn--accent"
                      onClick={() => void handleSaveEdit(piece)}
                    >
                      <Check size={12} />
                      <span>{t.common.save}</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--xs"
                      onClick={() => setEditingId(null)}
                    >
                      {t.common.cancel}
                    </button>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Active Piece Versions & LLM Song Coach */}
      {activePiece && (
        <>
          <section className="panel-section">
            <div className="panel-section__head">
              <h4>
                <Download size={14} />{' '}
                {locale === 'en-US' && activePiece.titleEn ? activePiece.titleEn : activePiece.title}
              </h4>
              <div className="action-row">
                <button
                  type="button"
                  className="btn btn--xs btn--accent"
                  disabled={exportingPieceKey !== null}
                  onClick={() =>
                    void handleExportPieceAudio(
                      activePiece.id,
                      locale === 'en-US' && activePiece.titleEn
                        ? activePiece.titleEn
                        : activePiece.title,
                      'm4a',
                    )
                  }
                  title={t.repertoire.exportAudioTooltip}
                >
                  {exportingPieceKey === `${activePiece.id}:m4a` ? (
                    <Loader2 size={12} className="spin" />
                  ) : (
                    <Download size={12} />
                  )}
                  <span>
                    {exportingPieceKey === `${activePiece.id}:m4a`
                      ? t.common.renderingAudio
                      : t.repertoire.exportActiveM4a}
                  </span>
                </button>
                <button
                  type="button"
                  className="btn btn--xs"
                  disabled={exportingPieceKey !== null}
                  onClick={() =>
                    void handleExportPieceAudio(
                      activePiece.id,
                      locale === 'en-US' && activePiece.titleEn
                        ? activePiece.titleEn
                        : activePiece.title,
                      'wav',
                    )
                  }
                >
                  {exportingPieceKey === `${activePiece.id}:wav` ? (
                    <Loader2 size={12} className="spin" />
                  ) : (
                    <Download size={12} />
                  )}
                  <span>
                    {exportingPieceKey === `${activePiece.id}:wav`
                      ? t.common.renderingAudio
                      : t.repertoire.exportActiveWav}
                  </span>
                </button>
              </div>
            </div>
          </section>

          <section className="panel-section">
            <div className="panel-section__head">
              <h4>
                <History size={14} /> {t.repertoire.versionsTitle}
              </h4>
            </div>
            <div className="action-row">
              <input
                type="text"
                className="input input--sm"
                placeholder={t.repertoire.snapshotLabelPlaceholder}
                value={snapshotLabel}
                onChange={(e) => setSnapshotLabel(e.target.value)}
              />
              <button
                type="button"
                className="btn btn--sm"
                onClick={() => void handleSaveSnapshot()}
              >
                {t.repertoire.saveSnapshot}
              </button>
            </div>
            {versions.length === 0 ? (
              <div className="muted-note">{t.repertoire.noVersions}</div>
            ) : (
              <div className="version-list">
                {versions.map((v) => {
                  const vid = v.versionId || v.id || '';
                  return (
                    <div key={vid} className="version-row">
                      <div>
                        <strong>
                          {v.versionNum !== undefined ? `v${v.versionNum} · ` : ''}
                          {v.label}
                        </strong>
                        <span className="muted-inline"> · {v.createdAt}</span>
                      </div>
                      <button
                        type="button"
                        className="btn btn--xs"
                        onClick={() => void handleRestoreVersion(vid)}
                      >
                        {t.repertoire.restoreSnapshot}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          <section className="panel-section">
            <div className="panel-section__head">
              <h4>
                <Sparkles size={14} /> {t.repertoire.coachTitle}
              </h4>
              <button
                type="button"
                className="btn btn--sm btn--accent"
                disabled={analyzing}
                onClick={() => void handleAnalyze(Boolean(analysis))}
              >
                <RefreshCw size={12} className={analyzing ? 'spin' : ''} />
                <span>
                  {analysis ? t.repertoire.refreshAnalysisBtn : t.repertoire.analyzeBtn}
                </span>
              </button>
            </div>

            {coachError && <ApiErrorAlert error={coachError} onOpenSettings={onOpenSettings} />}

            {!analysis && !coachError && (
              <div className="muted-note">{t.repertoire.noAnalysisYet}</div>
            )}

            {analysis && (
              <div className="coach-body">
                <div className="coach-block">
                  <h5>{t.repertoire.coachOverview}</h5>
                  <p>{analysis.overview}</p>
                </div>

                <div className="coach-block">
                  <h5>{t.repertoire.coachKeyHarmony}</h5>
                  <p>{analysis.keyAndHarmony}</p>
                </div>

                {analysis.technicalFocus.length > 0 && (
                  <div className="coach-block">
                    <h5>{t.repertoire.coachTechFocus}</h5>
                    <ul className="compact-list">
                      {analysis.technicalFocus.map((item, idx) => (
                        <li key={idx}>{item}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {analysis.practiceSteps.length > 0 && (
                  <div className="coach-block">
                    <h5>{t.repertoire.coachPracticeSteps}</h5>
                    <ol className="compact-list">
                      {analysis.practiceSteps.map((step, idx) => (
                        <li key={idx}>{step}</li>
                      ))}
                    </ol>
                  </div>
                )}

                <div className="coach-block">
                  <h5>{t.repertoire.coachSections}</h5>
                  <div className="timeline-list">
                    {analysis.sections.map((sec, idx) => {
                      const inSection =
                        currentMeasureIndex >= sec.startMeasure &&
                        currentMeasureIndex <= sec.endMeasure;
                      const isLooping =
                        loopRange?.pieceId === activePiece.id &&
                        loopRange.startMeasure === sec.startMeasure &&
                        loopRange.endMeasure === sec.endMeasure;

                      return (
                        <div
                          key={`${sec.name}-${idx}`}
                          className={`section-card ${inSection ? 'is-current' : ''}`}
                        >
                          <div className="section-card__top">
                            <div>
                              <strong>{sec.name}</strong>
                              <span className="badge badge--subtle">{sec.role}</span>
                              <span className="muted-inline">
                                M{sec.startMeasure + 1}–{sec.endMeasure + 1}
                              </span>
                            </div>
                            <div className="action-row">
                              <button
                                type="button"
                                className="btn btn--xs"
                                onClick={() => onJumpToMeasure(sec.startMeasure)}
                              >
                                <Play size={11} />
                                <span>{t.repertoire.jumpToMeasure}</span>
                              </button>
                              <button
                                type="button"
                                className={`btn btn--xs ${isLooping ? 'btn--accent' : ''}`}
                                onClick={() => toggleSectionLoop(sec)}
                              >
                                <Repeat size={11} />
                                <span>
                                  {isLooping ? t.repertoire.stopLoop : t.repertoire.loopSection}
                                </span>
                              </button>
                            </div>
                          </div>

                          <div className="energy-bar-wrap">
                            <span>
                              {t.repertoire.targetEnergy}: {Math.round(sec.targetEnergy * 100)}%
                            </span>
                            <div className="energy-bar">
                              <div
                                className="energy-bar__fill"
                                style={{ width: `${Math.round(sec.targetEnergy * 100)}%` }}
                              />
                            </div>
                          </div>

                          <div className="section-card__details">
                            <div>{sec.harmonicSummary}</div>
                            <div className="muted-inline">{sec.rhythmDifficulty}</div>
                            <div className="muted-inline">{sec.expressionTips}</div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="muted-note">
                  {t.repertoire.generatedBy}: {analysis.generatedByModel} · {analysis.createdAt}
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
};
