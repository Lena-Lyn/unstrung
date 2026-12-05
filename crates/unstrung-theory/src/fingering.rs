use std::collections::{BTreeMap, BTreeSet};

use unstrung_protocol::{
    ActionEvent, ActionSequence, ControlFrame, FingerAssignment, HandKeyframe, HandRole,
    UnstrungActFile, RelativeControlPoint,
};

/// Standard concert grand white key pitch (width including gap) in millimeters.
pub const WHITE_KEY_PITCH_MM: f32 = 23.5;
/// Lowest acoustic piano key (A0).
pub const MIN_PIANO_MIDI: u8 = 21;
/// Highest acoustic piano key (C8).
pub const MAX_PIANO_MIDI: u8 = 108;
/// Full depression depth of white piano keys in millimeters.
pub const KEY_DIP_WHITE_MM: f32 = 10.0;
/// Full depression depth of black piano keys in millimeters.
pub const KEY_DIP_BLACK_MM: f32 = 9.0;

/// Returns true if `midi` corresponds to a black key on a standard 12-TET keyboard.
pub fn is_black_key(midi: u8) -> bool {
    matches!(midi % 12, 1 | 3 | 6 | 8 | 10)
}

/// Maps any MIDI note (`0..=127`) to its physical key-center X coordinate in millimeters
/// along a standard 88-key piano keybed (left edge of A0 = `0.0 mm`, A0 center = `11.75 mm`,
/// C8 center = `1210.25 mm`). Strictly monotonically increasing with MIDI pitch.
pub fn midi_to_key_x_mm(midi: u8) -> f32 {
    let octave = (midi / 12) as i32;
    let pc = midi % 12;
    // White key index relative to C-1 (MIDI 0); A0 (MIDI 21) is white key index 12.
    const A0_WHITE_IDX: i32 = 12;
    let c_white_idx = octave * 7 - A0_WHITE_IDX;

    let white_offset_units: f32 = match pc {
        0 => 0.5,   // C
        1 => 0.94,  // C# (slightly left of C/D seam)
        2 => 1.5,   // D
        3 => 2.06,  // D# (slightly right of D/E seam)
        4 => 2.5,   // E
        5 => 3.5,   // F
        6 => 3.92,  // F# (slightly left of F/G seam)
        7 => 4.5,   // G
        8 => 5.00,  // G# (centered between G and A)
        9 => 5.5,   // A
        10 => 6.08, // A# (slightly right of A/B seam)
        11 => 6.5,  // B
        _ => 0.5,
    };
    (c_white_idx as f32 + white_offset_units) * WHITE_KEY_PITCH_MM
}

/// Computes realistic key depression depth in millimeters for a given MIDI note and velocity.
pub fn key_depth_for_velocity_mm(midi: u8, velocity: u8) -> f32 {
    let max_dip = if is_black_key(midi) {
        KEY_DIP_BLACK_MM
    } else {
        KEY_DIP_WHITE_MM
    };
    let norm = (velocity.clamp(1, 127) as f32) / 127.0;
    max_dip * (0.45 + 0.55 * norm)
}

/// Solves a deterministic 10-finger biomechanical piano fingering and smooth wrist trajectory
/// for a sequence of `ActionEvent`s and `ControlFrame`s.
pub fn solve_hand_keyframes(
    events: &[ActionEvent],
    controls: &[ControlFrame],
) -> Vec<HandKeyframe> {
    if events.is_empty() {
        return Vec::new();
    }

    let mut sorted_events = events.to_vec();
    sorted_events.sort_by(|a, b| {
        a.timestamp_ms
            .partial_cmp(&b.timestamp_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.is_note_on.cmp(&b.is_note_on))
            .then_with(|| a.midi.cmp(&b.midi))
    });

    let mut sorted_controls: Vec<&ControlFrame> =
        controls.iter().filter(|c| c.cc == 64).collect();
    sorted_controls.sort_by(|a, b| {
        a.timestamp_ms
            .partial_cmp(&b.timestamp_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let slices = build_time_slices(&sorted_events);
    if slices.is_empty() {
        return Vec::new();
    }

    let left_solved = solve_hand_sequence(&slices, HandRole::Left);
    let right_solved = solve_hand_sequence(&slices, HandRole::Right);

    let mut left_wrists: Vec<f32> = left_solved.iter().map(|s| s.wrist_x_mm).collect();
    let mut right_wrists: Vec<f32> = right_solved.iter().map(|s| s.wrist_x_mm).collect();
    smooth_wrist_trajectory(&mut left_wrists);
    smooth_wrist_trajectory(&mut right_wrists);

    let mut ctrl_cursor = 0usize;
    let mut sustain_pedal = 0.0f32;
    let mut keyframes = Vec::with_capacity(slices.len());

    for (idx, slice) in slices.iter().enumerate() {
        while let Some(c) = sorted_controls.get(ctrl_cursor) {
            if c.timestamp_ms <= slice.timestamp_ms + 1.0 {
                sustain_pedal = c.value.clamp(0.0, 1.0);
                ctrl_cursor += 1;
            } else {
                break;
            }
        }

        let mut fingers = Vec::with_capacity(
            left_solved[idx].assignments.len() + right_solved[idx].assignments.len(),
        );
        fingers.extend(left_solved[idx].assignments.iter().cloned());
        fingers.extend(right_solved[idx].assignments.iter().cloned());

        keyframes.push(HandKeyframe {
            timestamp_ms: slice.timestamp_ms,
            left_wrist_x_mm: left_wrists[idx],
            right_wrist_x_mm: right_wrists[idx],
            sustain_pedal,
            fingers,
        });
    }

    keyframes
}

/// Packs Layer 1..4 into a compact portable [`UnstrungActFile`].
pub fn build_unstrung_act(
    seq: &ActionSequence,
    trajectory: &[RelativeControlPoint],
    score_checksum: &str,
    broadcast_delay_ms: f32,
) -> UnstrungActFile {
    let hand_keyframes = solve_hand_keyframes(&seq.events, &seq.controls);
    UnstrungActFile {
        schema_version: if seq.schema_version > 0 {
            seq.schema_version
        } else {
            4
        },
        piece_id: seq.piece_id.clone(),
        title: seq.title.clone(),
        bpm: seq.bpm,
        duration_ms: seq.duration_ms,
        score_checksum: score_checksum.to_string(),
        broadcast_delay_ms: if broadcast_delay_ms.is_finite() && broadcast_delay_ms >= 0.0 {
            broadcast_delay_ms
        } else {
            240.0
        },
        relative_trajectory: trajectory.to_vec(),
        sound_events: seq.events.clone(),
        controls: seq.controls.clone(),
        hand_keyframes,
    }
}

/// Converts a 4-layer [`UnstrungActFile`] back into an [`ActionSequence`] for deterministic
/// audio/MIDI playback.
pub fn unstrung_act_to_action_sequence(act: &UnstrungActFile) -> ActionSequence {
    ActionSequence {
        schema_version: if act.schema_version > 0 {
            act.schema_version
        } else {
            4
        },
        piece_id: act.piece_id.clone(),
        title: act.title.clone(),
        bpm: if act.bpm.is_finite() && act.bpm > 0.0 {
            act.bpm
        } else {
            80.0
        },
        duration_ms: act.duration_ms,
        events: act.sound_events.clone(),
        controls: act.controls.clone(),
    }
}

#[derive(Debug, Clone)]
struct HandSliceData {
    notes: Vec<(u8, u8)>, // sorted (midi, velocity)
    new_midis: BTreeSet<u8>,
}

#[derive(Debug, Clone)]
struct TimeSlice {
    timestamp_ms: f64,
    left: HandSliceData,
    right: HandSliceData,
}

fn resolve_event_hand(ev: &ActionEvent) -> HandRole {
    match ev.hand {
        HandRole::Left => HandRole::Left,
        HandRole::Right => HandRole::Right,
        HandRole::Ensemble | HandRole::Direct => {
            if ev.midi < 60 {
                HandRole::Left
            } else {
                HandRole::Right
            }
        }
    }
}

fn build_time_slices(sorted_events: &[ActionEvent]) -> Vec<TimeSlice> {
    const CLUSTER_MS: f64 = 6.0;
    let mut left_active: BTreeMap<(u8, u8), u8> = BTreeMap::new();
    let mut right_active: BTreeMap<(u8, u8), u8> = BTreeMap::new();
    let mut slices = Vec::new();

    let mut i = 0usize;
    while i < sorted_events.len() {
        let cluster_start = sorted_events[i].timestamp_ms;
        let mut left_new = BTreeSet::new();
        let mut right_new = BTreeSet::new();

        while i < sorted_events.len() && (sorted_events[i].timestamp_ms - cluster_start) <= CLUSTER_MS
        {
            let ev = &sorted_events[i];
            let hand = resolve_event_hand(ev);
            let active_map = if hand == HandRole::Left {
                &mut left_active
            } else {
                &mut right_active
            };
            let new_set = if hand == HandRole::Left {
                &mut left_new
            } else {
                &mut right_new
            };

            let key = (ev.midi, ev.channel);
            if ev.is_note_on && ev.velocity > 0 {
                active_map.insert(key, ev.velocity);
                new_set.insert(ev.midi);
            } else {
                active_map.remove(&key);
            }
            i += 1;
        }

        slices.push(TimeSlice {
            timestamp_ms: cluster_start,
            left: HandSliceData {
                notes: select_playable_notes(&left_active),
                new_midis: left_new,
            },
            right: HandSliceData {
                notes: select_playable_notes(&right_active),
                new_midis: right_new,
            },
        });
    }

    slices
}

fn select_playable_notes(active: &BTreeMap<(u8, u8), u8>) -> Vec<(u8, u8)> {
    let mut deduped: BTreeMap<u8, u8> = BTreeMap::new();
    for (&(midi, _ch), &vel) in active {
        deduped
            .entry(midi)
            .and_modify(|v| *v = (*v).max(vel))
            .or_insert(vel);
    }
    let all: Vec<(u8, u8)> = deduped.into_iter().collect();
    if all.len() <= 5 {
        return all;
    }
    // Keep outer frame + 3 evenly distributed inner voices so 5 fingers represent wide chords cleanly.
    let mut selected = Vec::with_capacity(5);
    selected.push(all[0]);
    for step in 1..4 {
        let idx = (step * (all.len() - 1)) / 4;
        if !selected.iter().any(|p| p.0 == all[idx].0) {
            selected.push(all[idx]);
        }
    }
    if let Some(&last) = all.last()
        && !selected.iter().any(|p| p.0 == last.0)
    {
        selected.push(last);
    }
    selected.sort_by_key(|p| p.0);
    selected
}

#[derive(Debug, Clone)]
struct SolvedHandSlice {
    wrist_x_mm: f32,
    assignments: Vec<FingerAssignment>,
}

#[derive(Debug, Clone)]
struct HandCandidate {
    fingers: Vec<u8>, // aligned with active slice notes
    wrist_x_mm: f32,
    intrinsic_cost: f32,
}

fn neutral_finger_offset_mm(hand: HandRole, finger: u8) -> f32 {
    let idx = (finger.clamp(1, 5) - 1) as usize;
    const RIGHT_OFFSETS: [f32; 5] = [-38.0, -18.0, 0.0, 18.0, 38.0];
    const LEFT_OFFSETS: [f32; 5] = [38.0, 18.0, 0.0, -18.0, -38.0];
    if hand == HandRole::Left {
        LEFT_OFFSETS[idx]
    } else {
        RIGHT_OFFSETS[idx]
    }
}

/// Comfortable pairwise span in mm between `f_low` (lower MIDI finger) and `f_high` (higher MIDI finger).
fn pairwise_span_bounds_mm(hand: HandRole, f_low: u8, f_high: u8) -> (f32, f32) {
    // Convert to left-to-right anatomical rank:
    // Left hand: 5 -> 0, 4 -> 1, 3 -> 2, 2 -> 3, 1 -> 4
    // Right hand: 1 -> 0, 2 -> 1, 3 -> 2, 4 -> 3, 5 -> 4
    let rank = |f: u8| -> i32 {
        if hand == HandRole::Left {
            5 - f as i32
        } else {
            f as i32 - 1
        }
    };
    let r_lo = rank(f_low);
    let r_hi = rank(f_high);
    let diff = (r_hi - r_lo).abs();
    let uses_thumb = f_low == 1 || f_high == 1;
    match diff {
        1 => {
            if uses_thumb {
                (68.0, 128.0)
            } else {
                (38.0, 74.0)
            }
        }
        2 => {
            if uses_thumb {
                (112.0, 172.0)
            } else {
                (70.0, 118.0)
            }
        }
        3 => {
            if uses_thumb {
                (148.0, 205.0)
            } else {
                (100.0, 148.0)
            }
        }
        _ => (185.0, 232.0),
    }
}

fn generate_chord_finger_tuples(hand: HandRole, count: usize) -> Vec<Vec<u8>> {
    let ordered: [u8; 5] = if hand == HandRole::Left {
        [5, 4, 3, 2, 1]
    } else {
        [1, 2, 3, 4, 5]
    };

    fn recurse(
        ordered: &[u8; 5],
        start: usize,
        need: usize,
        cur: &mut Vec<u8>,
        out: &mut Vec<Vec<u8>>,
    ) {
        if cur.len() == need {
            out.push(cur.clone());
            return;
        }
        let rem = need - cur.len();
        for idx in start..=(5 - rem) {
            cur.push(ordered[idx]);
            recurse(ordered, idx + 1, need, cur, out);
            cur.pop();
        }
    }

    let mut out = Vec::new();
    let mut cur = Vec::new();
    recurse(&ordered, 0, count.clamp(1, 5), &mut cur, &mut out);
    out
}

fn build_slice_candidates(hand: HandRole, notes: &[(u8, u8)]) -> Vec<HandCandidate> {
    let tuples = generate_chord_finger_tuples(hand, notes.len());
    let mut cands = Vec::with_capacity(tuples.len());

    for fingers in tuples {
        let mut intrinsic_cost = 0.0f32;
        let mut wrist_sum = 0.0f32;

        for (i, &(midi, _)) in notes.iter().enumerate() {
            let f = fingers[i];
            let key_x = midi_to_key_x_mm(midi);
            wrist_sum += key_x - neutral_finger_offset_mm(hand, f);

            if is_black_key(midi) {
                if f == 1 {
                    intrinsic_cost += 4.5;
                } else if f == 5 {
                    intrinsic_cost += 2.2;
                }
            } else if f == 3 {
                intrinsic_cost -= 0.15;
            }
        }

        for i in 0..notes.len() {
            for j in (i + 1)..notes.len() {
                let dx = (midi_to_key_x_mm(notes[j].0) - midi_to_key_x_mm(notes[i].0)).abs();
                let (comfort, max_span) = pairwise_span_bounds_mm(hand, fingers[i], fingers[j]);
                if dx > max_span {
                    let over = dx - max_span;
                    intrinsic_cost += 25.0 + over * over * 0.08;
                } else if dx > comfort {
                    let over = dx - comfort;
                    intrinsic_cost += over * 0.18;
                } else if dx < 18.0 && (fingers[i] as i32 - fingers[j] as i32).abs() >= 2 {
                    intrinsic_cost += 4.0;
                }
            }
        }

        let wrist_x_mm = wrist_sum / notes.len() as f32;
        cands.push(HandCandidate {
            fingers,
            wrist_x_mm,
            intrinsic_cost,
        });
    }

    cands
}

fn transition_cost(
    hand: HandRole,
    prev_notes: &[(u8, u8)],
    prev: &HandCandidate,
    cur_notes: &[(u8, u8)],
    cur_new: &BTreeSet<u8>,
    cur: &HandCandidate,
) -> f32 {
    let mut cost = (cur.wrist_x_mm - prev.wrist_x_mm).abs() * 0.14;

    // 1. Held keys MUST keep the same finger unless forced.
    for (ci, &(midi, _)) in cur_notes.iter().enumerate() {
        if !cur_new.contains(&midi)
            && let Some(pi) = prev_notes.iter().position(|p| p.0 == midi)
            && prev.fingers[pi] != cur.fingers[ci]
        {
            cost += 80.0;
        }
    }

    // 2. Melodic voice-leading / crossover biomechanics between primary anchors.
    if let (Some(&(p_m, _)), Some(&(c_m, _))) = (prev_notes.last(), cur_notes.first())
        && let (Some(&p_f), Some(&c_f)) = (prev.fingers.last(), cur.fingers.first())
    {
        if cur_notes.len() == 1 && prev_notes.len() == 1 {
            let p_x = midi_to_key_x_mm(p_m);
            let c_x = midi_to_key_x_mm(c_m);
            let dx = c_x - p_x;
            let ascending = c_m > p_m;
            let descending = c_m < p_m;

            if c_m == p_m {
                if c_f != p_f {
                    cost += 2.5;
                }
            } else if c_f == p_f {
                cost += 6.0 + dx.abs() * 0.12;
            } else if hand == HandRole::Right {
                if ascending {
                    if c_f < p_f {
                        if c_f == 1 && p_f <= 4 && dx.abs() <= 78.0 {
                            cost += 2.2; // natural thumb pass under
                        } else {
                            cost += 26.0;
                        }
                    }
                } else if descending && c_f > p_f {
                    if p_f == 1 && c_f <= 4 && dx.abs() <= 78.0 {
                        cost += 2.2; // natural finger pass over thumb
                    } else {
                        cost += 26.0;
                    }
                }
            } else if hand == HandRole::Left {
                if descending {
                    if c_f < p_f {
                        if c_f == 1 && p_f <= 4 && dx.abs() <= 78.0 {
                            cost += 2.2;
                        } else {
                            cost += 26.0;
                        }
                    }
                } else if ascending && c_f > p_f {
                    if p_f == 1 && c_f <= 4 && dx.abs() <= 78.0 {
                        cost += 2.2;
                    } else {
                        cost += 26.0;
                    }
                }
            }
        } else {
            let _ = (p_m, c_m, p_f, c_f);
        }
    }

    cost
}

fn solve_hand_sequence(slices: &[TimeSlice], hand: HandRole) -> Vec<SolvedHandSlice> {
    let default_wrist_x = if hand == HandRole::Left {
        midi_to_key_x_mm(48)
    } else {
        midi_to_key_x_mm(72)
    };

    let active_indices: Vec<usize> = slices
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            let data = if hand == HandRole::Left { &s.left } else { &s.right };
            !data.notes.is_empty()
        })
        .map(|(idx, _)| idx)
        .collect();

    if active_indices.is_empty() {
        return vec![
            SolvedHandSlice {
                wrist_x_mm: default_wrist_x,
                assignments: Vec::new(),
            };
            slices.len()
        ];
    }

    let get_data = |idx: usize| -> &HandSliceData {
        if hand == HandRole::Left {
            &slices[idx].left
        } else {
            &slices[idx].right
        }
    };

    let mut all_cands: Vec<Vec<HandCandidate>> = Vec::with_capacity(active_indices.len());
    let mut dp_costs: Vec<Vec<f32>> = Vec::with_capacity(active_indices.len());
    let mut back_ptrs: Vec<Vec<usize>> = Vec::with_capacity(active_indices.len());

    for (pos, &slice_idx) in active_indices.iter().enumerate() {
        let data = get_data(slice_idx);
        let cands = build_slice_candidates(hand, &data.notes);
        if pos == 0 {
            let costs: Vec<f32> = cands.iter().map(|c| c.intrinsic_cost).collect();
            let ptrs = vec![0usize; cands.len()];
            dp_costs.push(costs);
            back_ptrs.push(ptrs);
        } else {
            let prev_data = get_data(active_indices[pos - 1]);
            let prev_cands = &all_cands[pos - 1];
            let prev_costs = &dp_costs[pos - 1];

            let mut cur_costs = Vec::with_capacity(cands.len());
            let mut cur_ptrs = Vec::with_capacity(cands.len());

            for cur_cand in &cands {
                let mut best_cost = f32::INFINITY;
                let mut best_prev = 0usize;
                for (pi, prev_cand) in prev_cands.iter().enumerate() {
                    let t_cost = transition_cost(
                        hand,
                        &prev_data.notes,
                        prev_cand,
                        &data.notes,
                        &data.new_midis,
                        cur_cand,
                    );
                    let total = prev_costs[pi] + t_cost + cur_cand.intrinsic_cost;
                    if total < best_cost {
                        best_cost = total;
                        best_prev = pi;
                    }
                }
                cur_costs.push(best_cost);
                cur_ptrs.push(best_prev);
            }
            dp_costs.push(cur_costs);
            back_ptrs.push(cur_ptrs);
        }
        all_cands.push(cands);
    }

    let last_pos = active_indices.len() - 1;
    let mut best_idx = dp_costs[last_pos]
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let mut chosen_cands = vec![0usize; active_indices.len()];
    for pos in (0..=last_pos).rev() {
        chosen_cands[pos] = best_idx;
        if pos > 0 {
            best_idx = back_ptrs[pos][best_idx];
        }
    }

    let mut out = vec![
        SolvedHandSlice {
            wrist_x_mm: default_wrist_x,
            assignments: Vec::new(),
        };
        slices.len()
    ];

    let mut first_wrist = default_wrist_x;
    for (pos, &slice_idx) in active_indices.iter().enumerate() {
        let data = get_data(slice_idx);
        let cand = &all_cands[pos][chosen_cands[pos]];
        if pos == 0 {
            first_wrist = cand.wrist_x_mm;
        }
        let assignments = data
            .notes
            .iter()
            .enumerate()
            .map(|(ni, &(midi, vel))| FingerAssignment {
                hand,
                finger: cand.fingers[ni],
                midi,
                key_x_mm: midi_to_key_x_mm(midi),
                key_depth_mm: key_depth_for_velocity_mm(midi, vel),
            })
            .collect();
        out[slice_idx] = SolvedHandSlice {
            wrist_x_mm: cand.wrist_x_mm,
            assignments,
        };
    }

    // Hold last known wrist position across release/rest slices without snapping back to default.
    let mut current_wrist = first_wrist;
    for slice in &mut out {
        if slice.assignments.is_empty() {
            slice.wrist_x_mm = current_wrist;
        } else {
            current_wrist = slice.wrist_x_mm;
        }
    }

    out
}

fn smooth_wrist_trajectory(wrists: &mut [f32]) {
    if wrists.len() <= 2 {
        return;
    }
    let snapshot = wrists.to_vec();
    for i in 1..(wrists.len() - 1) {
        wrists[i] = snapshot[i - 1] * 0.20 + snapshot[i] * 0.60 + snapshot[i + 1] * 0.20;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::BranchKind;

    fn note_ev(ts: f64, hand: HandRole, midi: u8, vel: u8, on: bool) -> ActionEvent {
        ActionEvent {
            timestamp_ms: ts,
            hand,
            channel: 0,
            midi,
            velocity: vel,
            is_note_on: on,
            measure_index: 0,
            branch: BranchKind::Standard,
        }
    }

    #[test]
    fn midi_to_key_x_mm_is_strictly_monotonic_and_physically_accurate() {
        let mut prev = f32::NEG_INFINITY;
        for m in 0..=127u8 {
            let x = midi_to_key_x_mm(m);
            assert!(x.is_finite(), "non-finite key x for {m}");
            assert!(x > prev, "non-monotonic key x at midi {m}: {x} <= {prev}");
            prev = x;
        }
        let a0 = midi_to_key_x_mm(21);
        let c4 = midi_to_key_x_mm(60);
        let c8 = midi_to_key_x_mm(108);
        assert!((a0 - 11.75).abs() < 0.01);
        assert!(c4 > 540.0 && c4 < 565.0);
        assert!((c8 - 1210.25).abs() < 0.01);
    }

    #[test]
    fn solve_hand_keyframes_assigns_ten_fingers_and_smooth_wrists() {
        let events = vec![
            note_ev(0.0, HandRole::Left, 48, 72, true),
            note_ev(0.0, HandRole::Left, 55, 70, true),
            note_ev(0.0, HandRole::Left, 60, 74, true),
            note_ev(0.0, HandRole::Right, 72, 82, true),
            note_ev(250.0, HandRole::Right, 72, 0, false),
            note_ev(250.0, HandRole::Right, 74, 84, true),
            note_ev(500.0, HandRole::Right, 74, 0, false),
            note_ev(500.0, HandRole::Right, 76, 88, true),
            note_ev(750.0, HandRole::Right, 76, 0, false),
            note_ev(750.0, HandRole::Right, 79, 92, true),
        ];
        let controls = vec![ControlFrame {
            timestamp_ms: 0.0,
            channel: 0,
            cc: 64,
            value: 0.78,
        }];

        let kfs = solve_hand_keyframes(&events, &controls);
        assert_eq!(kfs.len(), 4);
        assert!((kfs[0].sustain_pedal - 0.78).abs() < 1e-4);

        let left_fingers: Vec<u8> = kfs[0]
            .fingers
            .iter()
            .filter(|f| f.hand == HandRole::Left)
            .map(|f| f.finger)
            .collect();
        assert_eq!(left_fingers.len(), 3);
        assert!(left_fingers[0] > left_fingers[1] && left_fingers[1] > left_fingers[2]);

        for kf in &kfs {
            assert!(kf.left_wrist_x_mm > 200.0 && kf.left_wrist_x_mm < 700.0);
            assert!(kf.right_wrist_x_mm > 500.0 && kf.right_wrist_x_mm < 1100.0);
            for f in &kf.fingers {
                assert!((1..=5).contains(&f.finger));
                assert!(f.key_depth_mm > 3.0 && f.key_depth_mm <= 10.1);
                assert!((f.key_x_mm - midi_to_key_x_mm(f.midi)).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn unstrung_act_roundtrip_preserves_four_layers() {
        let seq = ActionSequence {
            schema_version: 4,
            piece_id: "test".to_string(),
            title: "Test".to_string(),
            bpm: 90.0,
            duration_ms: 500.0,
            events: vec![
                note_ev(0.0, HandRole::Left, 48, 70, true),
                note_ev(0.0, HandRole::Right, 72, 85, true),
                note_ev(450.0, HandRole::Right, 72, 0, false),
            ],
            controls: vec![ControlFrame {
                timestamp_ms: 0.0,
                channel: 0,
                cc: 64,
                value: 0.65,
            }],
        };
        let traj = vec![RelativeControlPoint {
            timestamp_ms: 0.0,
            measure_index: 0,
            beat_in_measure: 0.0,
            density: 0.5,
            dynamics: 0.7,
            sustain: 0.65,
            left_row_color: 1,
            right_octave_shift: 0,
            finger_count: 2,
        }];
        let act = build_unstrung_act(&seq, &traj, "abc123", 240.0);
        assert_eq!(act.relative_trajectory.len(), 1);
        assert_eq!(act.sound_events.len(), 3);
        assert!(!act.hand_keyframes.is_empty());
        assert_eq!(act.score_checksum, "abc123");
        assert!((act.broadcast_delay_ms - 240.0).abs() < 1e-3);

        let restored = unstrung_act_to_action_sequence(&act);
        assert_eq!(restored, seq);
    }

    #[test]
    fn ascending_scale_uses_smooth_thumb_pass_without_repeated_finger_jumps() {
        let scale = [60u8, 62, 64, 65, 67, 69, 71, 72];
        let mut events = Vec::new();
        for (i, &m) in scale.iter().enumerate() {
            let t = i as f64 * 120.0;
            events.push(note_ev(t, HandRole::Right, m, 80, true));
            events.push(note_ev(t + 100.0, HandRole::Right, m, 0, false));
        }
        let kfs = solve_hand_keyframes(&events, &[]);
        let pressed: Vec<u8> = kfs
            .iter()
            .filter_map(|kf| kf.fingers.first().map(|f| f.finger))
            .collect();
        assert_eq!(pressed.len(), 8);
        // Must NOT repeat the same finger across consecutive ascending scale steps.
        assert!(pressed.windows(2).all(|w| w[0] != w[1]));
        // Final release slice clears active fingers cleanly.
        assert!(kfs.last().unwrap().fingers.is_empty());
    }
}
