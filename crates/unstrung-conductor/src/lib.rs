pub mod analog;
pub mod engine;
pub mod error;
pub mod export;
pub mod kinematics;
pub mod marw_infer;
pub mod recorder;
mod typing;

pub use analog::{
    chord_trigger_for_hex, compute_strike_velocity, pad20_to_midi, tonnetz_hex,
    AnalogHardwareProcessor, TonnetzHexDef, MELODY_PAD_COUNT, MELODY_PAD_REL_SEMITONES,
    TONNETZ_HEX_COUNT, TONNETZ_HEX_GRID,
};
pub use engine::{
    AudioCommand, ConductorEngine, ConductorOutput, ConductorStepOutput, SynthCommand,
};
pub use error::ConductorError;
pub use export::{
    action_sequence_to_synth_timeline, synthesize_piece_timeline, ExtraCompiledMeasure,
    PieceExportSnapshot, TimedSynthCommand,
};
pub use kinematics::{
    key_coord, ClusterHand, KeyCoord, KeyImpulse, KeyInputOutcome, KinematicsSnapshot,
    KinematicsTracker,
};
pub use marw_infer::MarwInferenceEngine;
pub use recorder::{ActionRecorder, ReplayStep};
