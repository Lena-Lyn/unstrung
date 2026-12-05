pub mod error;
pub mod fingering;
pub mod harmony;
pub mod midi_io;
pub mod phrase;
pub mod style;

pub use error::TheoryError;
pub use fingering::{
    build_unstrung_act, is_black_key, key_depth_for_velocity_mm, unstrung_act_to_action_sequence,
    midi_to_key_x_mm, solve_hand_keyframes,
};
pub use harmony::{
    apply_row_chord_color, chord_intervals, chord_pc_intervals, chord_pitch_classes,
    derive_deterministic_branch, format_chord_symbol, generate_deterministic_branches,
    identify_chord_from_midis, is_note_in_key, legal_pitch_classes, parse_chord_symbol,
    pitch_class_name, project_notes_to_key, project_to_legal_harmony, scale_pitch_classes,
    snap_midi_to_legal, synthesize_standard_branch, voice_chord_for_category,
};
pub use midi_io::{
    estimate_key_krumhansl, export_action_sequence_to_midi, export_piece_to_midi, parse_midi_raw,
    parse_midi_to_piece, split_hands, ParsedMidiData, ParsedMidiNote,
};
pub use phrase::{
    ElasticGateDecision, GateDecisionReason, PhraseArcShaper, PhraseElasticGate,
    PhraseVelocityContext, VoiceRole,
};
pub use style::{apply_style_to_storyboard, extract_style_fingerprint};
