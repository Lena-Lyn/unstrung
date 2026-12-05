use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

use chrono::Utc;
use unstrung_protocol::{
    ActionSequence, ConcertPiece, Difficulty, Locale, MarwWeights, PieceSource, PieceSummary,
    SongAnalysis, StyleFingerprint, WeightSnapshotMeta,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config_loader::locale_tag;
use crate::error::ProviderError;

const MAX_SNAPSHOTS_PER_PROFILE: usize = 30;
const LATEST_SCHEMA_VERSION: i64 = 1;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct RepertoireFilter {
    pub q: Option<String>,
    pub tag: Option<String>,
    pub difficulty: Option<Difficulty>,
    pub tonic_pc: Option<u8>,
    pub favorite: Option<bool>,
    pub source: Option<PieceSource>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct PieceMetaPatch {
    pub title: Option<String>,
    pub title_en: Option<String>,
    pub subtitle: Option<String>,
    pub composer: Option<String>,
    pub composer_en: Option<String>,
    pub tags: Option<Vec<String>>,
    pub favorite: Option<bool>,
    pub difficulty: Option<Difficulty>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PieceVersionInfo {
    pub version_id: String,
    pub piece_id: String,
    pub version_num: u32,
    pub label: String,
    pub measure_count: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RecordingSummary {
    pub id: String,
    pub piece_id: String,
    pub title: String,
    pub bpm: f32,
    pub duration_ms: f64,
    pub event_count: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SeedReport {
    pub inserted_ids: Vec<String>,
    pub skipped_ids: Vec<String>,
}

/// Persistent SQLite store for repertoire pieces, version snapshots, cached LLM song
/// analyses, symbolic MIDI style fingerprints, MARW personal weight snapshots, and
/// lossless action sequence recordings.
pub struct RepertoireStore {
    conn: Mutex<Connection>,
}

impl RepertoireStore {
    /// Opens (or creates) a SQLite database file at `db_path` and runs schema migrations.
    pub fn open(db_path: &Path) -> Result<Self, ProviderError> {
        if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| {
                ProviderError::storage(
                    format!("failed to create database directory {}", parent.display()),
                    Some(e.to_string()),
                )
            })?;
        }
        let conn = Connection::open(db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.migrate()?;
        Ok(store)
    }

    /// Opens an isolated in-memory SQLite store (for testing or ephemeral sessions).
    pub fn open_in_memory() -> Result<Self, ProviderError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.migrate()?;
        Ok(store)
    }

    fn lock_conn(&self) -> Result<MutexGuard<'_, Connection>, ProviderError> {
        self.conn
            .lock()
            .map_err(|e| ProviderError::storage("SQLite connection mutex poisoned", Some(e.to_string())))
    }

    fn migrate(&self) -> Result<(), ProviderError> {
        let mut conn = self.lock_conn()?;
        let current_version: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
        if current_version >= LATEST_SCHEMA_VERSION {
            return Ok(());
        }

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS pieces (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                title_en TEXT NOT NULL DEFAULT '',
                composer TEXT NOT NULL DEFAULT '',
                composer_en TEXT NOT NULL DEFAULT '',
                home_tonic_pc INTEGER NOT NULL,
                is_minor_mode INTEGER NOT NULL DEFAULT 0,
                base_bpm REAL NOT NULL,
                measure_count INTEGER NOT NULL,
                duration_sec REAL NOT NULL,
                difficulty TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                favorite INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                piece_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS piece_versions (
                version_id TEXT PRIMARY KEY,
                piece_id TEXT NOT NULL,
                version_num INTEGER NOT NULL,
                label TEXT NOT NULL,
                measure_count INTEGER NOT NULL,
                piece_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(piece_id) REFERENCES pieces(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_piece_versions_lookup
                ON piece_versions(piece_id, version_num DESC);

            CREATE TABLE IF NOT EXISTS song_analyses (
                piece_id TEXT NOT NULL,
                locale TEXT NOT NULL,
                analysis_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (piece_id, locale),
                FOREIGN KEY(piece_id) REFERENCES pieces(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS style_fingerprints (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                style_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS weight_snapshots (
                profile_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                train_sec REAL NOT NULL,
                loss REAL NOT NULL,
                validator_passed INTEGER NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 0,
                marw_bytes BLOB NOT NULL,
                PRIMARY KEY (profile_id, version)
            );
            CREATE INDEX IF NOT EXISTS idx_weight_snapshots_active
                ON weight_snapshots(profile_id, is_active, version DESC);

            CREATE TABLE IF NOT EXISTS action_recordings (
                id TEXT PRIMARY KEY,
                piece_id TEXT NOT NULL,
                title TEXT NOT NULL,
                bpm REAL NOT NULL,
                duration_ms REAL NOT NULL,
                event_count INTEGER NOT NULL,
                sequence_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            PRAGMA user_version = 1;",
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Idempotently seeds `*.unstrung.json` files from `dir` into SQLite (only inserts pieces
    /// whose `id` does not already exist so user metadata edits are never overwritten).
    pub fn seed_repertoire_from_dir(&self, dir: &Path) -> Result<SeedReport, ProviderError> {
        if !dir.exists() || !dir.is_dir() {
            return Err(ProviderError::config_with_detail(
                format!("repertoire seed directory does not exist: {}", dir.display()),
                "Unable to locate *.unstrung.json seed files.",
                Some("Set storage.repertoire_seed_dir in config.toml or UNSTRUNG_REPERTOIRE_SEED_DIR.".to_string()),
            ));
        }

        let mut paths = Vec::new();
        let entries = fs::read_dir(dir).map_err(|e| {
            ProviderError::storage(
                format!("failed to list seed directory {}", dir.display()),
                Some(e.to_string()),
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|e| {
                ProviderError::storage("failed to read directory entry", Some(e.to_string()))
            })?;
            let path = entry.path();
            if path.is_file()
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".unstrung.json"))
            {
                paths.push(path);
            }
        }
        paths.sort();

        let mut parsed_pieces = Vec::with_capacity(paths.len());
        for path in &paths {
            let raw = fs::read_to_string(path).map_err(|e| {
                ProviderError::storage(
                    format!("failed to read seed file {}", path.display()),
                    Some(e.to_string()),
                )
            })?;
            let piece: ConcertPiece = serde_json::from_str(&raw).map_err(|e| {
                ProviderError::config_with_detail(
                    format!("invalid repertoire JSON in {}", path.display()),
                    e.to_string(),
                    None,
                )
            })?;
            validate_piece(&piece)?;
            parsed_pieces.push(piece);
        }

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_rfc3339();
        let mut report = SeedReport::default();

        for piece in &parsed_pieces {
            let existing: Option<(String, String, String)> = tx
                .query_row(
                    "SELECT source, piece_json, created_at FROM pieces WHERE id = ?1",
                    params![piece.id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;

            if let Some((source, existing_json, created_at)) = existing {
                if source == "seed"
                    && let Ok(mut existing_piece) =
                        serde_json::from_str::<ConcertPiece>(&existing_json)
                    && (existing_piece.measures != piece.measures
                        || existing_piece.default_channel_gains != piece.default_channel_gains)
                {
                    // Refresh seed score/measures while preserving all user-edited metadata
                    // (title, subtitle, composer, tags, favorite, difficulty, description).
                    existing_piece.home_tonic_pc = piece.home_tonic_pc;
                    existing_piece.is_minor_mode = piece.is_minor_mode;
                    existing_piece.base_bpm = piece.base_bpm;
                    existing_piece.beats_per_measure = piece.beats_per_measure;
                    existing_piece.default_arp_style = piece.default_arp_style.clone();
                    existing_piece.duration_sec = piece.duration_sec;
                    existing_piece.default_channel_gains = piece.default_channel_gains.clone();
                    existing_piece.measures = piece.measures.clone();
                    insert_or_replace_piece(&tx, &existing_piece, &created_at, &now)?;
                }
                report.skipped_ids.push(piece.id.clone());
                continue;
            }

            insert_or_replace_piece(&tx, piece, &now, &now)?;
            report.inserted_ids.push(piece.id.clone());
        }

        tx.commit()?;
        Ok(report)
    }

    pub fn list_pieces(&self, filter: &RepertoireFilter) -> Result<Vec<PieceSummary>, ProviderError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, title, title_en, composer, composer_en, home_tonic_pc,
                    is_minor_mode, base_bpm, measure_count, duration_sec,
                    difficulty, tags_json, favorite, source, description, updated_at
             FROM pieces
             ORDER BY favorite DESC, updated_at DESC, id ASC",
        )?;

        let q_lower = filter
            .q
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let tag_lower = filter
            .tag
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);

        let rows = stmt.query_map([], |row| {
            let difficulty_raw: String = row.get(10)?;
            let tags_raw: String = row.get(11)?;
            let source_raw: String = row.get(13)?;
            let description: String = row.get(14)?;
            Ok((
                PieceSummary {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    title_en: row.get(2)?,
                    composer: row.get(3)?,
                    composer_en: row.get(4)?,
                    home_tonic_pc: row.get::<_, u8>(5)?,
                    is_minor_mode: row.get::<_, i64>(6)? != 0,
                    base_bpm: row.get(7)?,
                    measure_count: row.get::<_, i64>(8)?.max(0) as usize,
                    duration_sec: row.get(9)?,
                    difficulty: parse_difficulty(&difficulty_raw).unwrap_or_default(),
                    tags: serde_json::from_str(&tags_raw).unwrap_or_default(),
                    favorite: row.get::<_, i64>(12)? != 0,
                    source: parse_source(&source_raw).unwrap_or_default(),
                    updated_at: row.get(15)?,
                },
                description,
            ))
        })?;

        let mut results = Vec::new();
        for row_res in rows {
            let (summary, description) = row_res?;
            if let Some(diff) = filter.difficulty
                && summary.difficulty != diff
            {
                continue;
            }
            if let Some(tonic) = filter.tonic_pc
                && summary.home_tonic_pc != tonic
            {
                continue;
            }
            if let Some(fav) = filter.favorite
                && summary.favorite != fav
            {
                continue;
            }
            if let Some(src) = filter.source
                && summary.source != src
            {
                continue;
            }
            if let Some(ref tag) = tag_lower
                && !summary.tags.iter().any(|t| t.to_lowercase() == *tag)
            {
                continue;
            }
            if let Some(ref q) = q_lower {
                let matches = summary.title.to_lowercase().contains(q)
                    || summary.title_en.to_lowercase().contains(q)
                    || summary.composer.to_lowercase().contains(q)
                    || summary.composer_en.to_lowercase().contains(q)
                    || description.to_lowercase().contains(q)
                    || summary.tags.iter().any(|t| t.to_lowercase().contains(q));
                if !matches {
                    continue;
                }
            }
            results.push(summary);
        }
        Ok(results)
    }

    pub fn get_piece(&self, id: &str) -> Result<ConcertPiece, ProviderError> {
        let conn = self.lock_conn()?;
        let json: Option<String> = conn
            .query_row(
                "SELECT piece_json FROM pieces WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .optional()?;

        let raw = json.ok_or_else(|| ProviderError::not_found("piece", id))?;
        serde_json::from_str(&raw).map_err(|e| {
            ProviderError::storage(
                format!("corrupted piece_json for '{id}'"),
                Some(e.to_string()),
            )
        })
    }

    pub fn upsert_piece(&self, piece: &ConcertPiece) -> Result<PieceSummary, ProviderError> {
        validate_piece(piece)?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let now = now_rfc3339();
        let created_at: String = tx
            .query_row(
                "SELECT created_at FROM pieces WHERE id = ?1",
                params![piece.id],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or_else(|| now.clone());

        insert_or_replace_piece(&tx, piece, &created_at, &now)?;
        tx.commit()?;
        Ok(piece_to_summary(piece, now))
    }

    pub fn update_piece_meta(
        &self,
        id: &str,
        patch: &PieceMetaPatch,
    ) -> Result<ConcertPiece, ProviderError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let row: Option<(String, String)> = tx
            .query_row(
                "SELECT piece_json, created_at FROM pieces WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        let (raw_json, created_at) = row.ok_or_else(|| ProviderError::not_found("piece", id))?;
        let mut piece: ConcertPiece = serde_json::from_str(&raw_json).map_err(|e| {
            ProviderError::storage(
                format!("corrupted piece_json for '{id}'"),
                Some(e.to_string()),
            )
        })?;

        if let Some(ref title) = patch.title {
            let trimmed = title.trim();
            if trimmed.is_empty() {
                return Err(ProviderError::config("piece title cannot be empty"));
            }
            piece.title = trimmed.to_string();
        }
        if let Some(ref title_en) = patch.title_en {
            piece.title_en = title_en.trim().to_string();
        }
        if let Some(ref subtitle) = patch.subtitle {
            piece.subtitle = subtitle.trim().to_string();
        }
        if let Some(ref composer) = patch.composer {
            piece.composer = composer.trim().to_string();
        }
        if let Some(ref composer_en) = patch.composer_en {
            piece.composer_en = composer_en.trim().to_string();
        }
        if let Some(ref tags) = patch.tags {
            piece.tags = tags
                .iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect();
        }
        if let Some(fav) = patch.favorite {
            piece.favorite = fav;
        }
        if let Some(diff) = patch.difficulty {
            piece.difficulty = diff;
        }
        if let Some(ref desc) = patch.description {
            piece.description = desc.clone();
        }

        let now = now_rfc3339();
        insert_or_replace_piece(&tx, &piece, &created_at, &now)?;
        tx.commit()?;
        Ok(piece)
    }

    pub fn delete_piece(&self, id: &str) -> Result<(), ProviderError> {
        let conn = self.lock_conn()?;
        let affected = conn.execute("DELETE FROM pieces WHERE id = ?1", params![id])?;
        if affected == 0 {
            return Err(ProviderError::not_found("piece", id));
        }
        Ok(())
    }

    pub fn save_piece_version(
        &self,
        piece_id: &str,
        label: &str,
        piece: &ConcertPiece,
    ) -> Result<PieceVersionInfo, ProviderError> {
        validate_piece(piece)?;
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let exists: Option<i64> = tx
            .query_row("SELECT 1 FROM pieces WHERE id = ?1", params![piece_id], |r| r.get(0))
            .optional()?;
        if exists.is_none() {
            return Err(ProviderError::not_found("piece", piece_id));
        }

        let next_num: u32 = tx.query_row(
            "SELECT COALESCE(MAX(version_num), 0) + 1 FROM piece_versions WHERE piece_id = ?1",
            params![piece_id],
            |r| r.get(0),
        )?;

        let mut normalized = piece.clone();
        normalized.id = piece_id.to_string();
        let piece_json = serde_json::to_string(&normalized).map_err(|e| {
            ProviderError::storage("failed to serialize piece version", Some(e.to_string()))
        })?;

        let version_id = Uuid::new_v4().to_string();
        let created_at = now_rfc3339();
        let measure_count = normalized.measures.len();
        let clean_label = if label.trim().is_empty() {
            format!("v{next_num}")
        } else {
            label.trim().to_string()
        };

        tx.execute(
            "INSERT INTO piece_versions (version_id, piece_id, version_num, label, measure_count, piece_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                version_id,
                piece_id,
                next_num,
                clean_label,
                measure_count as i64,
                piece_json,
                created_at
            ],
        )?;
        tx.commit()?;

        Ok(PieceVersionInfo {
            version_id,
            piece_id: piece_id.to_string(),
            version_num: next_num,
            label: clean_label,
            measure_count,
            created_at,
        })
    }

    pub fn list_piece_versions(&self, piece_id: &str) -> Result<Vec<PieceVersionInfo>, ProviderError> {
        let conn = self.lock_conn()?;
        let exists: Option<i64> = conn
            .query_row("SELECT 1 FROM pieces WHERE id = ?1", params![piece_id], |r| r.get(0))
            .optional()?;
        if exists.is_none() {
            return Err(ProviderError::not_found("piece", piece_id));
        }

        let mut stmt = conn.prepare(
            "SELECT version_id, piece_id, version_num, label, measure_count, created_at
             FROM piece_versions
             WHERE piece_id = ?1
             ORDER BY version_num DESC",
        )?;
        let rows = stmt.query_map(params![piece_id], |row| {
            Ok(PieceVersionInfo {
                version_id: row.get(0)?,
                piece_id: row.get(1)?,
                version_num: row.get(2)?,
                label: row.get(3)?,
                measure_count: row.get::<_, i64>(4)?.max(0) as usize,
                created_at: row.get(5)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn restore_piece_version(
        &self,
        piece_id: &str,
        version_id: &str,
    ) -> Result<ConcertPiece, ProviderError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let version_json: Option<String> = tx
            .query_row(
                "SELECT piece_json FROM piece_versions WHERE piece_id = ?1 AND version_id = ?2",
                params![piece_id, version_id],
                |row| row.get(0),
            )
            .optional()?;

        let raw = version_json
            .ok_or_else(|| ProviderError::not_found("piece_version", format!("{piece_id}:{version_id}")))?;
        let mut piece: ConcertPiece = serde_json::from_str(&raw).map_err(|e| {
            ProviderError::storage("corrupted piece version JSON", Some(e.to_string()))
        })?;
        piece.id = piece_id.to_string();

        let created_at: String = tx
            .query_row(
                "SELECT created_at FROM pieces WHERE id = ?1",
                params![piece_id],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or_else(now_rfc3339);

        let now = now_rfc3339();
        insert_or_replace_piece(&tx, &piece, &created_at, &now)?;
        tx.commit()?;
        Ok(piece)
    }

    pub fn get_song_analysis(
        &self,
        piece_id: &str,
        locale: Locale,
    ) -> Result<Option<SongAnalysis>, ProviderError> {
        let conn = self.lock_conn()?;
        let locale_str = locale_tag(locale);
        let raw: Option<String> = conn
            .query_row(
                "SELECT analysis_json FROM song_analyses WHERE piece_id = ?1 AND locale = ?2",
                params![piece_id, locale_str],
                |row| row.get(0),
            )
            .optional()?;

        raw.map(|json| {
            serde_json::from_str(&json).map_err(|e| {
                ProviderError::storage("corrupted song_analysis JSON", Some(e.to_string()))
            })
        })
        .transpose()
    }

    pub fn save_song_analysis(&self, analysis: &SongAnalysis) -> Result<(), ProviderError> {
        if analysis.piece_id.trim().is_empty() || analysis.locale.trim().is_empty() {
            return Err(ProviderError::config(
                "song analysis requires non-empty piece_id and locale",
            ));
        }
        let json = serde_json::to_string(analysis).map_err(|e| {
            ProviderError::storage("failed to serialize song analysis", Some(e.to_string()))
        })?;
        let conn = self.lock_conn()?;
        let exists: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM pieces WHERE id = ?1",
                params![analysis.piece_id],
                |r| r.get(0),
            )
            .optional()?;
        if exists.is_none() {
            return Err(ProviderError::not_found("piece", &analysis.piece_id));
        }
        let created_at = if analysis.created_at.trim().is_empty() {
            now_rfc3339()
        } else {
            analysis.created_at.clone()
        };
        conn.execute(
            "INSERT OR REPLACE INTO song_analyses (piece_id, locale, analysis_json, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![analysis.piece_id, analysis.locale, json, created_at],
        )?;
        Ok(())
    }

    pub fn list_styles(&self) -> Result<Vec<StyleFingerprint>, ProviderError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT style_json FROM style_fingerprints ORDER BY created_at DESC, id ASC",
        )?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row_res in rows {
            let raw = row_res?;
            let style: StyleFingerprint = serde_json::from_str(&raw).map_err(|e| {
                ProviderError::storage("corrupted style_fingerprint JSON", Some(e.to_string()))
            })?;
            out.push(style);
        }
        Ok(out)
    }

    pub fn get_style(&self, id: &str) -> Result<StyleFingerprint, ProviderError> {
        let conn = self.lock_conn()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT style_json FROM style_fingerprints WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .optional()?;
        let json = raw.ok_or_else(|| ProviderError::not_found("style_fingerprint", id))?;
        serde_json::from_str(&json).map_err(|e| {
            ProviderError::storage("corrupted style_fingerprint JSON", Some(e.to_string()))
        })
    }

    pub fn save_style(&self, style: &StyleFingerprint) -> Result<(), ProviderError> {
        if style.id.trim().is_empty() || style.name.trim().is_empty() {
            return Err(ProviderError::config(
                "style fingerprint requires non-empty id and name",
            ));
        }
        let json = serde_json::to_string(style).map_err(|e| {
            ProviderError::storage("failed to serialize style fingerprint", Some(e.to_string()))
        })?;
        let created_at = if style.created_at.trim().is_empty() {
            now_rfc3339()
        } else {
            style.created_at.clone()
        };
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO style_fingerprints (id, name, style_json, created_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![style.id, style.name, json, created_at],
        )?;
        Ok(())
    }

    pub fn delete_style(&self, id: &str) -> Result<(), ProviderError> {
        let conn = self.lock_conn()?;
        let affected = conn.execute("DELETE FROM style_fingerprints WHERE id = ?1", params![id])?;
        if affected == 0 {
            return Err(ProviderError::not_found("style_fingerprint", id));
        }
        Ok(())
    }

    pub fn list_profiles(&self) -> Result<Vec<String>, ProviderError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT DISTINCT profile_id FROM weight_snapshots ORDER BY profile_id ASC",
        )?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn list_weight_snapshots(
        &self,
        profile_id: &str,
    ) -> Result<Vec<WeightSnapshotMeta>, ProviderError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT profile_id, version, created_at, train_sec, loss, validator_passed, is_active
             FROM weight_snapshots
             WHERE profile_id = ?1
             ORDER BY version DESC",
        )?;
        let rows = stmt.query_map(params![profile_id], |row| {
            Ok(WeightSnapshotMeta {
                profile_id: row.get(0)?,
                version: row.get(1)?,
                created_at: row.get(2)?,
                train_sec: row.get(3)?,
                loss: row.get(4)?,
                validator_passed: row.get::<_, i64>(5)? != 0,
                is_active: row.get::<_, i64>(6)? != 0,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Persists an immutable MARW v1 weight snapshot for `profile_id`, validating the binary
    /// header/length (`182,912` bytes), capping retained snapshots at 30 per profile, and
    /// activating the snapshot atomically when `validator_passed` is true.
    pub fn save_weight_snapshot(
        &self,
        profile_id: &str,
        marw_bytes: &[u8],
        train_sec: f32,
        loss: f32,
        validator_passed: bool,
    ) -> Result<WeightSnapshotMeta, ProviderError> {
        let profile = profile_id.trim();
        if profile.is_empty() {
            return Err(ProviderError::config("profile_id must not be empty"));
        }
        if !train_sec.is_finite() || !loss.is_finite() {
            return Err(ProviderError::invalid_response(
                "marw_trainer",
                "non-finite training metrics",
                None,
                None,
            ));
        }

        MarwWeights::from_bytes(marw_bytes).map_err(|e| {
            ProviderError::invalid_response(
                "marw",
                "invalid MARW v1 binary weight payload",
                Some(e.to_string()),
                None,
            )
        })?;

        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let next_version: u32 = tx.query_row(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM weight_snapshots WHERE profile_id = ?1",
            params![profile],
            |r| r.get(0),
        )?;

        if validator_passed {
            tx.execute(
                "UPDATE weight_snapshots SET is_active = 0 WHERE profile_id = ?1",
                params![profile],
            )?;
        }

        let created_at = now_rfc3339();
        let is_active = validator_passed;
        tx.execute(
            "INSERT INTO weight_snapshots
                (profile_id, version, created_at, train_sec, loss, validator_passed, is_active, marw_bytes)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                profile,
                next_version,
                created_at,
                train_sec,
                loss,
                i64::from(validator_passed),
                i64::from(is_active),
                marw_bytes
            ],
        )?;

        // Enforce 30-snapshot cap per profile while never deleting the active snapshot.
        let total_count: i64 = tx.query_row(
            "SELECT COUNT(*) FROM weight_snapshots WHERE profile_id = ?1",
            params![profile],
            |r| r.get(0),
        )?;
        let excess = total_count - MAX_SNAPSHOTS_PER_PROFILE as i64;
        if excess > 0 {
            tx.execute(
                "DELETE FROM weight_snapshots
                 WHERE profile_id = ?1
                   AND version IN (
                       SELECT version FROM weight_snapshots
                       WHERE profile_id = ?1 AND is_active = 0
                       ORDER BY version ASC
                       LIMIT ?2
                   )",
                params![profile, excess],
            )?;
        }

        tx.commit()?;
        Ok(WeightSnapshotMeta {
            profile_id: profile.to_string(),
            version: next_version,
            created_at,
            train_sec,
            loss,
            validator_passed,
            is_active,
        })
    }

    pub fn get_active_weight_bytes(&self, profile_id: &str) -> Result<Option<Vec<u8>>, ProviderError> {
        let conn = self.lock_conn()?;
        conn.query_row(
            "SELECT marw_bytes FROM weight_snapshots
             WHERE profile_id = ?1 AND is_active = 1
             ORDER BY version DESC LIMIT 1",
            params![profile_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn rollback_weight_snapshot(
        &self,
        profile_id: &str,
        version: u32,
    ) -> Result<WeightSnapshotMeta, ProviderError> {
        let mut conn = self.lock_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let row: Option<(String, f32, f32, bool)> = tx
            .query_row(
                "SELECT created_at, train_sec, loss, validator_passed
                 FROM weight_snapshots
                 WHERE profile_id = ?1 AND version = ?2",
                params![profile_id, version],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get::<_, i64>(3)? != 0,
                    ))
                },
            )
            .optional()?;

        let (created_at, train_sec, loss, validator_passed) =
            row.ok_or_else(|| ProviderError::not_found("weight_snapshot", format!("{profile_id}:v{version}")))?;

        tx.execute(
            "UPDATE weight_snapshots SET is_active = 0 WHERE profile_id = ?1",
            params![profile_id],
        )?;
        tx.execute(
            "UPDATE weight_snapshots SET is_active = 1 WHERE profile_id = ?1 AND version = ?2",
            params![profile_id, version],
        )?;
        tx.commit()?;

        Ok(WeightSnapshotMeta {
            profile_id: profile_id.to_string(),
            version,
            created_at,
            train_sec,
            loss,
            validator_passed,
            is_active: true,
        })
    }

    pub fn save_recording(
        &self,
        id: &str,
        seq: &ActionSequence,
    ) -> Result<RecordingSummary, ProviderError> {
        let clean_id = id.trim();
        if clean_id.is_empty() {
            return Err(ProviderError::config("recording id must not be empty"));
        }
        let sequence_json = serde_json::to_string(seq).map_err(|e| {
            ProviderError::storage("failed to serialize action sequence", Some(e.to_string()))
        })?;
        let created_at = now_rfc3339();
        let event_count = seq.events.len();

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT OR REPLACE INTO action_recordings
                (id, piece_id, title, bpm, duration_ms, event_count, sequence_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                clean_id,
                seq.piece_id,
                seq.title,
                seq.bpm,
                seq.duration_ms,
                event_count as i64,
                sequence_json,
                created_at
            ],
        )?;

        Ok(RecordingSummary {
            id: clean_id.to_string(),
            piece_id: seq.piece_id.clone(),
            title: seq.title.clone(),
            bpm: seq.bpm,
            duration_ms: seq.duration_ms,
            event_count,
            created_at,
        })
    }

    pub fn list_recordings(&self) -> Result<Vec<RecordingSummary>, ProviderError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, piece_id, title, bpm, duration_ms, event_count, created_at
             FROM action_recordings
             ORDER BY created_at DESC, id ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(RecordingSummary {
                id: row.get(0)?,
                piece_id: row.get(1)?,
                title: row.get(2)?,
                bpm: row.get(3)?,
                duration_ms: row.get(4)?,
                event_count: row.get::<_, i64>(5)?.max(0) as usize,
                created_at: row.get(6)?,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn get_recording(&self, id: &str) -> Result<ActionSequence, ProviderError> {
        let conn = self.lock_conn()?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT sequence_json FROM action_recordings WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .optional()?;
        let json = raw.ok_or_else(|| ProviderError::not_found("action_recording", id))?;
        serde_json::from_str(&json).map_err(|e| {
            ProviderError::storage("corrupted action_sequence JSON", Some(e.to_string()))
        })
    }

    pub fn delete_recording(&self, id: &str) -> Result<(), ProviderError> {
        let conn = self.lock_conn()?;
        let affected = conn.execute("DELETE FROM action_recordings WHERE id = ?1", params![id])?;
        if affected == 0 {
            return Err(ProviderError::not_found("action_recording", id));
        }
        Ok(())
    }

    /// Convenience helper listing unique tags currently present in the repertoire.
    pub fn list_tags(&self) -> Result<Vec<String>, ProviderError> {
        let pieces = self.list_pieces(&RepertoireFilter::default())?;
        let mut seen = HashSet::new();
        let mut tags = Vec::new();
        for p in pieces {
            for tag in p.tags {
                let key = tag.to_lowercase();
                if seen.insert(key) {
                    tags.push(tag);
                }
            }
        }
        tags.sort();
        Ok(tags)
    }
}

pub fn piece_to_summary(piece: &ConcertPiece, updated_at: String) -> PieceSummary {
    PieceSummary {
        id: piece.id.clone(),
        title: piece.title.clone(),
        title_en: piece.title_en.clone(),
        composer: piece.composer.clone(),
        composer_en: piece.composer_en.clone(),
        home_tonic_pc: piece.home_tonic_pc,
        is_minor_mode: piece.is_minor_mode,
        base_bpm: piece.base_bpm,
        measure_count: piece.measures.len(),
        duration_sec: piece.duration_sec,
        difficulty: piece.difficulty,
        tags: piece.tags.clone(),
        favorite: piece.favorite,
        source: piece.source,
        updated_at,
    }
}

fn validate_piece(piece: &ConcertPiece) -> Result<(), ProviderError> {
    if piece.id.trim().is_empty() {
        return Err(ProviderError::config("ConcertPiece id must not be empty"));
    }
    if piece.title.trim().is_empty() {
        return Err(ProviderError::config("ConcertPiece title must not be empty"));
    }
    if piece.home_tonic_pc >= 12 {
        return Err(ProviderError::config(format!(
            "ConcertPiece home_tonic_pc {} out of range 0..12",
            piece.home_tonic_pc
        )));
    }
    if !piece.base_bpm.is_finite() || piece.base_bpm <= 0.0 {
        return Err(ProviderError::config("ConcertPiece base_bpm must be > 0"));
    }
    Ok(())
}

fn insert_or_replace_piece(
    conn: &Connection,
    piece: &ConcertPiece,
    created_at: &str,
    updated_at: &str,
) -> Result<(), ProviderError> {
    let tags_json = serde_json::to_string(&piece.tags).map_err(|e| {
        ProviderError::storage("failed to serialize piece tags", Some(e.to_string()))
    })?;
    let piece_json = serde_json::to_string(piece).map_err(|e| {
        ProviderError::storage("failed to serialize ConcertPiece", Some(e.to_string()))
    })?;

    conn.execute(
        "INSERT INTO pieces (
            id, title, title_en, composer, composer_en,
            home_tonic_pc, is_minor_mode, base_bpm, measure_count, duration_sec,
            difficulty, tags_json, favorite, source, description,
            piece_json, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            title_en = excluded.title_en,
            composer = excluded.composer,
            composer_en = excluded.composer_en,
            home_tonic_pc = excluded.home_tonic_pc,
            is_minor_mode = excluded.is_minor_mode,
            base_bpm = excluded.base_bpm,
            measure_count = excluded.measure_count,
            duration_sec = excluded.duration_sec,
            difficulty = excluded.difficulty,
            tags_json = excluded.tags_json,
            favorite = excluded.favorite,
            source = excluded.source,
            description = excluded.description,
            piece_json = excluded.piece_json,
            updated_at = excluded.updated_at",
        params![
            piece.id,
            piece.title,
            piece.title_en,
            piece.composer,
            piece.composer_en,
            piece.home_tonic_pc,
            i64::from(piece.is_minor_mode),
            piece.base_bpm,
            piece.measures.len() as i64,
            piece.duration_sec,
            difficulty_to_str(piece.difficulty),
            tags_json,
            i64::from(piece.favorite),
            source_to_str(piece.source),
            piece.description,
            piece_json,
            created_at,
            updated_at
        ],
    )?;
    Ok(())
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339()
}

fn difficulty_to_str(d: Difficulty) -> &'static str {
    match d {
        Difficulty::Beginner => "beginner",
        Difficulty::Intermediate => "intermediate",
        Difficulty::Advanced => "advanced",
        Difficulty::Concert => "concert",
    }
}

fn parse_difficulty(s: &str) -> Option<Difficulty> {
    match s {
        "beginner" => Some(Difficulty::Beginner),
        "intermediate" => Some(Difficulty::Intermediate),
        "advanced" => Some(Difficulty::Advanced),
        "concert" => Some(Difficulty::Concert),
        _ => None,
    }
}

fn source_to_str(s: PieceSource) -> &'static str {
    match s {
        PieceSource::Seed => "seed",
        PieceSource::MidiImport => "midi_import",
        PieceSource::AudioSeparation => "audio_separation",
        PieceSource::HummingStoryboard => "humming_storyboard",
        PieceSource::LlmComposed => "llm_composed",
        PieceSource::UserEdited => "user_edited",
    }
}

fn parse_source(s: &str) -> Option<PieceSource> {
    match s {
        "seed" => Some(PieceSource::Seed),
        "midi_import" => Some(PieceSource::MidiImport),
        "audio_separation" => Some(PieceSource::AudioSeparation),
        "humming_storyboard" => Some(PieceSource::HummingStoryboard),
        "llm_composed" => Some(PieceSource::LlmComposed),
        "user_edited" => Some(PieceSource::UserEdited),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{
        ActionEvent, BranchKind, ControlFrame, HandRole, MeasureScore, SongSectionAnalysis,
    };
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn assets_repertoire_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire")
    }

    #[test]
    fn seeds_repertoire_idempotently_and_supports_filters_crud_and_versions() {
        let store = RepertoireStore::open_in_memory().unwrap();
        let seed_dir = assets_repertoire_dir();

        let first_seed = store.seed_repertoire_from_dir(&seed_dir).unwrap();
        assert!(first_seed.inserted_ids.len() >= 4);
        assert!(first_seed.skipped_ids.is_empty());

        // Modify a piece's metadata before re-seeding to prove idempotency preserves user edits.
        let updated = store
            .update_piece_meta(
                "canon_variation",
                &PieceMetaPatch {
                    favorite: Some(true),
                    tags: Some(vec!["baroque".to_string(), "custom-tag".to_string()]),
                    title: Some("Canon Custom Title".to_string()),
                    difficulty: Some(Difficulty::Advanced),
                    description: Some("Updated description".to_string()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(updated.favorite);
        assert_eq!(updated.title, "Canon Custom Title");

        let second_seed = store.seed_repertoire_from_dir(&seed_dir).unwrap();
        assert!(second_seed.inserted_ids.is_empty());
        assert_eq!(second_seed.skipped_ids.len(), first_seed.inserted_ids.len());

        let reloaded = store.get_piece("canon_variation").unwrap();
        assert_eq!(reloaded.title, "Canon Custom Title");
        assert!(reloaded.favorite);
        assert_eq!(reloaded.description, "Updated description");

        // Filter tests: tag, favorite, difficulty, tonic_pc, q, source
        let favs = store
            .list_pieces(&RepertoireFilter {
                favorite: Some(true),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(favs.len(), 1);
        assert_eq!(favs[0].id, "canon_variation");

        let tag_matches = store
            .list_pieces(&RepertoireFilter {
                tag: Some("custom-tag".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(tag_matches.len(), 1);

        let q_matches = store
            .list_pieces(&RepertoireFilter {
                q: Some("beethoven".to_string()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(q_matches.len(), 1);
        assert_eq!(q_matches[0].id, "moonlight_sonata");

        let d_tonic = store
            .list_pieces(&RepertoireFilter {
                tonic_pc: Some(2),
                ..Default::default()
            })
            .unwrap();
        assert!(d_tonic.len() >= 2);

        // Versioning + restore
        let v1 = store
            .save_piece_version("canon_variation", "snapshot 1", &reloaded)
            .unwrap();
        assert_eq!(v1.version_num, 1);

        let mut modified = reloaded.clone();
        modified.title = "Canon V2".to_string();
        modified.measures.push(MeasureScore {
            measure_index: modified.measures.len() as u32,
            section_name: "Coda".to_string(),
            beats_per_measure: 4.0,
            rubato_factor: 1.0,
            causal_note: String::new(),
            chords: vec![],
            melody: vec![],
        });
        store.upsert_piece(&modified).unwrap();
        let v2 = store
            .save_piece_version("canon_variation", "with coda", &modified)
            .unwrap();
        assert_eq!(v2.version_num, 2);

        let versions = store.list_piece_versions("canon_variation").unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0].version_id, v2.version_id);

        let restored = store
            .restore_piece_version("canon_variation", &v1.version_id)
            .unwrap();
        assert_eq!(restored.title, "Canon Custom Title");
        assert_eq!(restored.measures.len(), reloaded.measures.len());

        // Delete piece & verify cascade
        store.delete_piece("canon_variation").unwrap();
        let missing = store.get_piece("canon_variation").unwrap_err();
        assert_eq!(missing.error_code(), "NOT_FOUND");
    }

    #[test]
    fn caches_song_analysis_and_styles_and_recordings() {
        let store = RepertoireStore::open_in_memory().unwrap();
        store.seed_repertoire_from_dir(&assets_repertoire_dir()).unwrap();

        let analysis = SongAnalysis {
            piece_id: "moonlight_sonata".to_string(),
            locale: "zh-CN".to_string(),
            overview: "C# minor triplet adagio".to_string(),
            key_and_harmony: "C# minor with Neapolitan bII and chromatic bass descent".to_string(),
            technical_focus: vec!["Left-hand octave bass sustain".to_string()],
            practice_steps: vec!["Isolate bars 0-3 at 54 BPM".to_string()],
            sections: vec![SongSectionAnalysis {
                name: "Intro".to_string(),
                start_measure: 0,
                end_measure: 3,
                role: "intro".to_string(),
                harmonic_summary: "i - i/b7 - VI - bII6".to_string(),
                rhythm_difficulty: "low".to_string(),
                expression_tips: "soft damper pedal".to_string(),
                target_energy: 0.35,
            }],
            generated_by_model: "unit-test-model".to_string(),
            created_at: "2026-11-22T00:00:00Z".to_string(),
        };
        store.save_song_analysis(&analysis).unwrap();
        // Verify upsert_piece does not cascade-delete cached song analyses.
        let mut moonlight = store.get_piece("moonlight_sonata").unwrap();
        moonlight.favorite = true;
        store.upsert_piece(&moonlight).unwrap();
        let fetched = store.get_song_analysis("moonlight_sonata", Locale::ZhCn).unwrap().unwrap();
        assert_eq!(fetched, analysis);
        assert!(store.get_song_analysis("moonlight_sonata", Locale::EnUs).unwrap().is_none());

        let style = StyleFingerprint {
            id: "chopin_waltz".to_string(),
            name: "Waltz Style".to_string(),
            source_files: vec!["sample.mid".to_string()],
            created_at: "2026-11-22T00:00:00Z".to_string(),
            harmonic_transitions: BTreeMap::from([("0->7".to_string(), 0.65)]),
            onset_subdivision_hist: [0.0625; 16],
            accompaniment_voicings: vec![vec![0, 7, 12]],
            left_register: [36, 60],
            right_register: [60, 88],
            phrase_velocity_curve: [0.4, 0.5, 0.7, 0.85, 0.9, 0.8, 0.6, 0.45],
            avg_bpm: 92.0,
            polyphony_density: 3.4,
            syncopation_index: 0.22,
            summary: "3/4 lyrical arpeggio".to_string(),
        };
        store.save_style(&style).unwrap();
        assert_eq!(store.list_styles().unwrap().len(), 1);
        assert_eq!(store.get_style("chopin_waltz").unwrap(), style);
        store.delete_style("chopin_waltz").unwrap();
        assert_eq!(store.list_styles().unwrap().len(), 0);

        let seq = ActionSequence {
            schema_version: 4,
            piece_id: "moonlight_sonata".to_string(),
            title: "Take 1".to_string(),
            bpm: 84.0,
            duration_ms: 1500.0,
            events: vec![ActionEvent {
                timestamp_ms: 100.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 65,
                velocity: 78,
                is_note_on: true,
                measure_index: 0,
                branch: BranchKind::Standard,
            }],
            controls: vec![ControlFrame {
                timestamp_ms: 100.0,
                channel: 0,
                cc: 64,
                value: 0.8,
            }],
        };
        let rec_summary = store.save_recording("rec_1", &seq).unwrap();
        assert_eq!(rec_summary.event_count, 1);
        assert_eq!(store.list_recordings().unwrap().len(), 1);
        assert_eq!(store.get_recording("rec_1").unwrap(), seq);
    }

    #[test]
    fn enforces_30_immutable_marw_snapshots_and_atomic_rollback() {
        let store = RepertoireStore::open_in_memory().unwrap();
        let profile = "performer_alpha";

        for i in 1..=35u32 {
            let mut w = MarwWeights::neutral(i);
            w.user_bias[0] = (i as f32 * 0.005).min(0.24);
            let bytes = w.to_bytes();
            let meta = store
                .save_weight_snapshot(profile, &bytes, 1.2, 0.5 / i as f32, true)
                .unwrap();
            assert_eq!(meta.version, i);
            assert!(meta.is_active);
        }

        let snapshots = store.list_weight_snapshots(profile).unwrap();
        assert_eq!(snapshots.len(), 30);
        // Versions 1..=5 were pruned, 6..=35 remain, 35 is active.
        assert_eq!(snapshots.first().unwrap().version, 35);
        assert!(snapshots.first().unwrap().is_active);
        assert_eq!(snapshots.last().unwrap().version, 6);

        // Rollback atomically to version 10 and verify exact bytes restored.
        let rolled = store.rollback_weight_snapshot(profile, 10).unwrap();
        assert_eq!(rolled.version, 10);
        assert!(rolled.is_active);

        let active_bytes = store.get_active_weight_bytes(profile).unwrap().unwrap();
        let decoded = MarwWeights::from_bytes(&active_bytes).unwrap();
        assert_eq!(decoded.header.snapshot_version, 10);
        assert!((decoded.user_bias[0] - 0.05).abs() < 1e-6);

        // Save one more snapshot after rollback; active version becomes 36 and total remains 30.
        let w36 = MarwWeights::neutral(36).to_bytes();
        store
            .save_weight_snapshot(profile, &w36, 0.8, 0.01, true)
            .unwrap();
        assert_eq!(store.list_weight_snapshots(profile).unwrap().len(), 30);
        let active_after = MarwWeights::from_bytes(
            &store.get_active_weight_bytes(profile).unwrap().unwrap(),
        )
        .unwrap();
        assert_eq!(active_after.header.snapshot_version, 36);
    }
}
