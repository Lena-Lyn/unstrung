use unstrung_protocol::{ActionEvent, ActionSequence, ControlFrame, RelativeControlPoint};

use crate::error::ConductorError;

const MAX_RECORDED_EVENTS: usize = 200_000;
const MAX_RECORDED_CONTROLS: usize = 200_000;
const MAX_RECORDED_TRAJECTORY: usize = 100_000;

/// Output produced by one deterministic tick of [`ActionRecorder::advance_replay`].
#[derive(Debug, Clone, Default)]
pub struct ReplayStep {
    pub events: Vec<ActionEvent>,
    pub controls: Vec<ControlFrame>,
    pub finished: bool,
}

/// Lossless [`ActionEvent`] + [`ControlFrame`] recorder & deterministic replayer with JSON and
/// Standard MIDI File export.
#[derive(Debug, Clone)]
pub struct ActionRecorder {
    recording: bool,
    replaying: bool,
    start_ms: f64,
    duration_ms: f64,
    piece_id: String,
    title: String,
    bpm: f32,
    events: Vec<ActionEvent>,
    controls: Vec<ControlFrame>,
    trajectory: Vec<RelativeControlPoint>,
    replay_elapsed_ms: f64,
    replay_last_tick_ms: Option<f64>,
    event_cursor: usize,
    control_cursor: usize,
}

impl Default for ActionRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl ActionRecorder {
    pub fn new() -> Self {
        Self {
            recording: false,
            replaying: false,
            start_ms: 0.0,
            duration_ms: 0.0,
            piece_id: String::new(),
            title: String::new(),
            bpm: 80.0,
            events: Vec::new(),
            controls: Vec::new(),
            trajectory: Vec::new(),
            replay_elapsed_ms: 0.0,
            replay_last_tick_ms: None,
            event_cursor: 0,
            control_cursor: 0,
        }
    }

    pub fn is_recording(&self) -> bool {
        self.recording
    }

    pub fn is_replaying(&self) -> bool {
        self.replaying
    }

    pub fn start_recording(&mut self, now_ms: f64, piece_id: &str, title: &str, bpm: f32) {
        self.replaying = false;
        self.recording = true;
        self.start_ms = now_ms;
        self.duration_ms = 0.0;
        self.piece_id = piece_id.to_string();
        self.title = title.to_string();
        self.bpm = if bpm.is_finite() && bpm > 0.0 {
            bpm
        } else {
            80.0
        };
        self.events.clear();
        self.controls.clear();
        self.trajectory.clear();
    }

    pub fn stop_recording(&mut self, now_ms: f64) {
        if self.recording {
            self.duration_ms = (now_ms - self.start_ms).max(0.0);
            self.recording = false;
        }
    }

    pub fn clear(&mut self) {
        self.recording = false;
        self.replaying = false;
        self.duration_ms = 0.0;
        self.events.clear();
        self.controls.clear();
        self.trajectory.clear();
        self.replay_elapsed_ms = 0.0;
        self.replay_last_tick_ms = None;
        self.event_cursor = 0;
        self.control_cursor = 0;
    }

    pub fn record_action(&mut self, mut event: ActionEvent, now_ms: f64) {
        if !self.recording || self.events.len() >= MAX_RECORDED_EVENTS {
            return;
        }
        event.timestamp_ms = (now_ms - self.start_ms).max(0.0);
        self.duration_ms = self.duration_ms.max(event.timestamp_ms);
        self.events.push(event);
    }

    pub fn record_control(&mut self, mut frame: ControlFrame, now_ms: f64) {
        if !self.recording || self.controls.len() >= MAX_RECORDED_CONTROLS {
            return;
        }
        frame.timestamp_ms = (now_ms - self.start_ms).max(0.0);
        self.duration_ms = self.duration_ms.max(frame.timestamp_ms);
        self.controls.push(frame);
    }

    pub fn record_trajectory_point(&mut self, mut point: RelativeControlPoint, now_ms: f64) {
        if !self.recording || self.trajectory.len() >= MAX_RECORDED_TRAJECTORY {
            return;
        }
        point.timestamp_ms = (now_ms - self.start_ms).max(0.0);
        self.duration_ms = self.duration_ms.max(point.timestamp_ms);
        self.trajectory.push(point);
    }

    pub fn trajectory(&self) -> &[RelativeControlPoint] {
        &self.trajectory
    }

    pub fn set_trajectory(&mut self, mut points: Vec<RelativeControlPoint>) {
        points.sort_by(|a, b| {
            a.timestamp_ms
                .partial_cmp(&b.timestamp_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.trajectory = points;
    }

    pub fn start_replay(&mut self, now_ms: f64) -> Result<(), ConductorError> {
        if self.events.is_empty() && self.controls.is_empty() {
            return Err(ConductorError::InvalidRecording(
                "cannot start replay: recorded sequence is empty".to_string(),
            ));
        }
        self.recording = false;
        self.replaying = true;
        self.replay_elapsed_ms = 0.0;
        self.replay_last_tick_ms = Some(now_ms);
        self.event_cursor = 0;
        self.control_cursor = 0;
        Ok(())
    }

    pub fn stop_replay(&mut self) {
        self.replaying = false;
        self.replay_last_tick_ms = None;
    }

    /// Advances deterministic replay up to `now_ms`, returning all newly due actions & controls.
    pub fn advance_replay(&mut self, now_ms: f64) -> ReplayStep {
        if !self.replaying {
            return ReplayStep::default();
        }
        let dt_ms = self
            .replay_last_tick_ms
            .map(|prev| (now_ms - prev).max(0.0))
            .unwrap_or(0.0);
        self.replay_last_tick_ms = Some(now_ms);
        self.replay_elapsed_ms += dt_ms;

        let mut step = ReplayStep::default();
        while let Some(ev) = self.events.get(self.event_cursor) {
            if ev.timestamp_ms <= self.replay_elapsed_ms {
                step.events.push(ev.clone());
                self.event_cursor += 1;
            } else {
                break;
            }
        }
        while let Some(ctrl) = self.controls.get(self.control_cursor) {
            if ctrl.timestamp_ms <= self.replay_elapsed_ms {
                step.controls.push(ctrl.clone());
                self.control_cursor += 1;
            } else {
                break;
            }
        }

        if self.event_cursor >= self.events.len() && self.control_cursor >= self.controls.len() {
            self.replaying = false;
            self.replay_last_tick_ms = None;
            step.finished = true;
        }
        step
    }

    pub fn snapshot(&self, now_ms: f64) -> ActionSequence {
        let dur = if self.recording {
            (now_ms - self.start_ms).max(self.duration_ms)
        } else {
            self.duration_ms
        };
        ActionSequence {
            schema_version: 4,
            piece_id: self.piece_id.clone(),
            title: self.title.clone(),
            bpm: self.bpm,
            duration_ms: (dur * 10.0).round() / 10.0,
            events: self.events.clone(),
            controls: self.controls.clone(),
        }
    }

    pub fn load_sequence(&mut self, mut seq: ActionSequence) -> Result<(), ConductorError> {
        if !seq.bpm.is_finite() || seq.bpm <= 0.0 {
            return Err(ConductorError::InvalidRecording(format!(
                "invalid sequence BPM {}",
                seq.bpm
            )));
        }
        for ev in &seq.events {
            if !ev.timestamp_ms.is_finite() || ev.timestamp_ms < 0.0 {
                return Err(ConductorError::InvalidRecording(
                    "action event contains invalid timestamp".to_string(),
                ));
            }
            if ev.channel > 15 {
                return Err(ConductorError::InvalidChannel(ev.channel));
            }
            if ev.midi > 127 {
                return Err(ConductorError::InvalidNote(ev.midi));
            }
        }
        for c in &seq.controls {
            if !c.timestamp_ms.is_finite() || c.timestamp_ms < 0.0 {
                return Err(ConductorError::InvalidRecording(
                    "control frame contains invalid timestamp".to_string(),
                ));
            }
            if c.channel > 15 {
                return Err(ConductorError::InvalidChannel(c.channel));
            }
        }

        seq.events.sort_by(|a, b| {
            a.timestamp_ms
                .partial_cmp(&b.timestamp_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        seq.controls.sort_by(|a, b| {
            a.timestamp_ms
                .partial_cmp(&b.timestamp_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let computed_dur = seq
            .events
            .last()
            .map(|e| e.timestamp_ms)
            .unwrap_or(0.0)
            .max(seq.controls.last().map(|c| c.timestamp_ms).unwrap_or(0.0))
            .max(seq.duration_ms);

        self.recording = false;
        self.replaying = false;
        self.piece_id = seq.piece_id;
        self.title = seq.title;
        self.bpm = seq.bpm;
        self.duration_ms = computed_dur;
        self.events = seq.events;
        self.controls = seq.controls;
        self.replay_elapsed_ms = 0.0;
        self.replay_last_tick_ms = None;
        self.event_cursor = 0;
        self.control_cursor = 0;
        Ok(())
    }

    pub fn export_json(&self, now_ms: f64) -> Result<String, ConductorError> {
        serde_json::to_string_pretty(&self.snapshot(now_ms))
            .map_err(|e| ConductorError::InvalidRecording(format!("JSON serialize failed: {e}")))
    }

    pub fn import_json(&mut self, json: &str) -> Result<(), ConductorError> {
        let seq: ActionSequence = serde_json::from_str(json)
            .map_err(|e| ConductorError::InvalidRecording(format!("JSON parse failed: {e}")))?;
        self.load_sequence(seq)
    }

    pub fn export_midi(&self, now_ms: f64) -> Result<Vec<u8>, ConductorError> {
        Ok(unstrung_theory::export_action_sequence_to_midi(
            &self.snapshot(now_ms),
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{BranchKind, HandRole};

    #[test]
    fn recorder_json_midi_and_deterministic_replay_round_trip() {
        let mut rec = ActionRecorder::new();
        rec.start_recording(1000.0, "demo", "Demo", 96.0);
        rec.record_action(
            ActionEvent {
                timestamp_ms: 0.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 72,
                velocity: 84,
                is_note_on: true,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
            1000.0,
        );
        rec.record_control(
            ControlFrame {
                timestamp_ms: 0.0,
                channel: 0,
                cc: 64,
                value: 0.8,
            },
            1050.0,
        );
        rec.record_action(
            ActionEvent {
                timestamp_ms: 0.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 72,
                velocity: 0,
                is_note_on: false,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
            1250.0,
        );
        rec.stop_recording(1300.0);

        let json = rec.export_json(1300.0).expect("export json");
        let midi = rec.export_midi(1300.0).expect("export midi");
        assert!(midi.starts_with(b"MThd"));

        let mut rec2 = ActionRecorder::new();
        rec2.import_json(&json).expect("import json");
        rec2.start_replay(5000.0).expect("start replay");

        let s0 = rec2.advance_replay(5000.0);
        assert_eq!(s0.events.len(), 1);
        assert!(!s0.finished);

        let s1 = rec2.advance_replay(5100.0);
        assert_eq!(s1.controls.len(), 1);
        assert!(!s1.finished);

        let s2 = rec2.advance_replay(5300.0);
        assert_eq!(s2.events.len(), 1);
        assert!(s2.finished);
    }
}
