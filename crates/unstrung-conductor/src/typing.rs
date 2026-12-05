use std::collections::BTreeMap;

use unstrung_protocol::{
    BranchKind, BranchSet, ChordSpec, HandRole, InstrumentBlend, KeyAction, KeyKind,
    PhraseShapingConfig, RawKeyEvent, TypingSubMode, TypingTelemetry,
};
use unstrung_theory::{PhraseArcShaper, PhraseElasticGate, PhraseVelocityContext, VoiceRole};

#[derive(Debug, Clone)]
pub(crate) struct CompiledMeasure {
    pub measure_index: u32,
    pub section_name: String,
    pub causal_note: String,
    pub beats_per_measure: f32,
    pub rubato_factor: f32,
    pub dynamics: f32,
    pub pedal_depth: f32,
    pub articulation: String,
    pub root_rel_pc: u8,
    pub is_minor: bool,
    pub tension: f32,
    pub chord_symbol: String,
    pub chord_spec: ChordSpec,
    pub chords: Vec<(f32, ChordSpec)>,
    pub branches: BranchSet,
}

#[derive(Debug, Clone)]
pub(crate) struct TypingStep {
    pub measure_index: u32,
    pub beat: f32,
    pub melody_notes: Vec<u8>,
    pub melody_vels: Vec<u8>,
    pub melody_channels: Vec<u8>,
    pub accomp_notes: Vec<u8>,
    pub accomp_vels: Vec<u8>,
    pub accomp_channel: u8,
    pub arpeggio_spread_ms: f32,
    pub pedal_depth: f32,
    pub pedal_refresh: bool,
    pub duration_beats: f32,
    pub chord_symbol: String,
    pub ornament_notes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct TypingNoteRequest {
    pub hand: HandRole,
    pub channel: u8,
    pub midi: u8,
    pub velocity: u8,
    pub delay_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TypingKeyPlan {
    pub release_all_drop_pedal: bool,
    pub release_left: bool,
    pub release_right: bool,
    pub sustain_immediate: Option<f32>,
    pub sustain_restore_45ms: Option<f32>,
    pub notes: Vec<TypingNoteRequest>,
    pub backspace_resolve: Option<(u8, u8, u64)>,
    pub new_measure_index: Option<u32>,
    pub active_branch: BranchKind,
    pub chord_symbol_changed: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TypingEnvelopePlan {
    pub release_notes_drop_pedal: Option<bool>,
    pub sustain_cc64: Option<f32>,
    pub blend_override: Option<InstrumentBlend>,
}

/// Self-contained Typing-to-Music v4 stepper & pause-sustain envelope manager.
#[derive(Debug, Clone)]
pub(crate) struct TypingState {
    steps_by_branch: BTreeMap<BranchKind, Vec<TypingStep>>,
    step_index: usize,
    last_hit_ms: Option<f64>,
    pause_phase: String,
    base_sustain: f32,
    current_sustain: f32,
    pedal_lift_until_ms: f64,
    voices_released: bool,
    wpm_ema: f32,
    last_down_ms: Option<f64>,
    auto_branch: BranchKind,
    semantic_branch_hold: u8,
    strings_boost: f32,
    last_applied_strings_boost: f32,
    last_melody_notes: Vec<u8>,
    last_chord_root_midi: u8,
    last_melody_channel: u8,
    last_accomp_channel: u8,
    pub backspace_gen: u64,
    long_dwell_key: String,
}

impl Default for TypingState {
    fn default() -> Self {
        Self {
            steps_by_branch: BTreeMap::new(),
            step_index: 0,
            last_hit_ms: None,
            pause_phase: "idle".to_string(),
            base_sustain: 0.72,
            current_sustain: 0.0,
            pedal_lift_until_ms: 0.0,
            voices_released: true,
            wpm_ema: 0.0,
            last_down_ms: None,
            auto_branch: BranchKind::Standard,
            semantic_branch_hold: 0,
            strings_boost: 0.0,
            last_applied_strings_boost: 0.0,
            last_melody_notes: vec![72],
            last_chord_root_midi: 48,
            last_melody_channel: 0,
            last_accomp_channel: 0,
            backspace_gen: 0,
            long_dwell_key: String::new(),
        }
    }
}

impl TypingState {
    pub fn reset_for_mode_switch(&mut self, entering_typing: bool) {
        self.last_hit_ms = None;
        self.pause_phase = "idle".to_string();
        self.current_sustain = 0.0;
        self.voices_released = true;
        self.strings_boost = 0.0;
        self.pedal_lift_until_ms = 0.0;
        self.semantic_branch_hold = 0;
        self.backspace_gen = self.backspace_gen.wrapping_add(1);
        if entering_typing {
            self.auto_branch = BranchKind::Standard;
        }
    }

    pub fn reset_cursor(&mut self) {
        self.step_index = 0;
        self.last_melody_channel = 0;
        self.last_accomp_channel = 0;
    }

    pub fn seek_measure(&mut self, measure_index: u32) {
        if let Some(steps) = self.steps_by_branch.get(&BranchKind::Standard)
            && let Some(pos) = steps.iter().position(|s| s.measure_index == measure_index)
        {
            self.step_index = pos;
        }
    }

    pub fn rebuild_steps(&mut self, measures: &[CompiledMeasure]) {
        self.steps_by_branch.clear();
        for kind in BranchKind::ALL {
            self.steps_by_branch
                .insert(kind, flatten_typing_steps(measures, kind));
        }
        let std_len = self
            .steps_by_branch
            .get(&BranchKind::Standard)
            .map(|v| v.len())
            .unwrap_or(0);
        if std_len == 0 {
            self.step_index = 0;
        } else if self.step_index >= std_len {
            self.step_index %= std_len;
        }
    }

    pub fn is_active(&self) -> bool {
        self.pause_phase != "idle"
    }

    pub fn voices_released(&self) -> bool {
        self.voices_released
    }

    pub fn current_sustain(&self) -> f32 {
        self.current_sustain
    }

    pub fn set_current_sustain(&mut self, val: f32) {
        self.current_sustain = val;
    }

    pub fn strings_boost(&self) -> f32 {
        self.strings_boost
    }

    pub fn effective_branch(&self, sub_mode: TypingSubMode, active_branch: BranchKind) -> BranchKind {
        match sub_mode {
            TypingSubMode::ScoreFollow => self.auto_branch,
            TypingSubMode::SemanticVariation | TypingSubMode::LlmCompose => {
                if self.semantic_branch_hold > 0 {
                    self.auto_branch
                } else {
                    match active_branch {
                        BranchKind::DarkMinor
                        | BranchKind::Jazz
                        | BranchKind::Baroque
                        | BranchKind::VampImprov => active_branch,
                        _ => self.auto_branch,
                    }
                }
            }
        }
    }

    pub fn on_llm_branch_hint(&mut self, sub_mode: TypingSubMode, recommended: BranchKind) {
        if matches!(
            sub_mode,
            TypingSubMode::LlmCompose | TypingSubMode::SemanticVariation
        ) {
            self.auto_branch = recommended;
            self.semantic_branch_hold = 8;
        }
    }

    pub fn to_telemetry(&self, sub_mode: TypingSubMode) -> TypingTelemetry {
        TypingTelemetry {
            sub_mode,
            wpm: self.wpm_ema.round(),
            pause_phase: self.pause_phase.clone(),
            step_index: self.step_index,
            total_steps: self
                .steps_by_branch
                .get(&BranchKind::Standard)
                .map(|v| v.len())
                .unwrap_or(0),
            sustain_tail: self.current_sustain,
            auto_branch: self.auto_branch,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_key(
        &mut self,
        ev: &RawKeyEvent,
        now_ms: f64,
        measures: &[CompiledMeasure],
        home_tonic_pc: u8,
        piece_is_minor: bool,
        sub_mode: TypingSubMode,
        active_branch: BranchKind,
        last_chord_symbol: &str,
        phrase_cfg: &PhraseShapingConfig,
        elastic_gate: &mut PhraseElasticGate,
    ) -> TypingKeyPlan {
        let mut plan = TypingKeyPlan {
            active_branch: self.effective_branch(sub_mode, active_branch),
            ..Default::default()
        };

        if ev.code == "Escape" {
            if ev.action == KeyAction::Down {
                self.pause_phase = "idle".to_string();
                self.current_sustain = 0.0;
                self.base_sustain = 0.0;
                self.voices_released = true;
                self.last_hit_ms = None;
                self.pedal_lift_until_ms = 0.0;
                self.backspace_gen = self.backspace_gen.wrapping_add(1);
                plan.release_all_drop_pedal = true;
            }
            return plan;
        }

        if ev.action == KeyAction::Up {
            if matches!(ev.key_kind, KeyKind::Char | KeyKind::Space)
                && ev.dwell_ms >= 130.0
                && self.long_dwell_key != ev.code
            {
                self.base_sustain = (self.base_sustain.max(0.72) + 0.14).min(0.95);
                self.current_sustain = self.base_sustain;
                self.long_dwell_key = ev.code.clone();
                if self.pause_phase != "idle" && !self.voices_released {
                    self.last_hit_ms = Some(now_ms);
                }
                plan.sustain_immediate = Some(self.current_sustain);
            }
            return plan;
        }

        if self.long_dwell_key == ev.code {
            self.long_dwell_key.clear();
        }

        let iki_ms = if let Some(prev_ms) = self.last_down_ms
            && self.pause_phase != "idle"
        {
            (now_ms - prev_ms).max(0.0) as f32
        } else {
            200.0
        };

        let is_punct_or_control = matches!(
            ev.key_kind,
            KeyKind::Enter
                | KeyKind::Backspace
                | KeyKind::PunctComma
                | KeyKind::PunctPeriod
                | KeyKind::PunctQuestion
                | KeyKind::PunctExclaim
        );
        let cur_eff_branch = self.effective_branch(sub_mode, active_branch);
        let current_step_beats = self
            .steps_by_branch
            .get(&cur_eff_branch)
            .or_else(|| self.steps_by_branch.get(&BranchKind::Standard))
            .and_then(|s| s.get(self.step_index))
            .map(|s| s.duration_beats)
            .unwrap_or(0.5);
        if !is_punct_or_control
            && self.last_down_ms.is_some()
            && !elastic_gate
                .evaluate(now_ms, current_step_beats, 1.0, phrase_cfg)
                .should_advance
        {
            return plan;
        }
        self.last_down_ms = Some(now_ms);

        let inst_wpm = 12_000.0 / iki_ms.clamp(50.0, 1200.0);
        self.wpm_ema = if self.wpm_ema <= 1.0 {
            inst_wpm
        } else {
            self.wpm_ema * 0.55 + inst_wpm * 0.45
        };

        let wpm_branch = if self.wpm_ema < 35.0 {
            BranchKind::Sparse
        } else if self.wpm_ema <= 85.0 {
            BranchKind::Standard
        } else {
            BranchKind::Virtuoso
        };

        match sub_mode {
            TypingSubMode::ScoreFollow => {
                self.semantic_branch_hold = 0;
                self.auto_branch = wpm_branch;
            }
            TypingSubMode::SemanticVariation => match ev.key_kind {
                KeyKind::PunctQuestion => {
                    self.auto_branch = BranchKind::DarkMinor;
                    self.semantic_branch_hold = 6;
                }
                KeyKind::PunctExclaim => {
                    self.auto_branch = BranchKind::Virtuoso;
                    self.semantic_branch_hold = 6;
                }
                KeyKind::PunctComma => {
                    self.auto_branch = BranchKind::Sparse;
                    self.semantic_branch_hold = 3;
                }
                KeyKind::PunctPeriod => {
                    self.semantic_branch_hold = 0;
                    self.auto_branch = if self.wpm_ema < 35.0 {
                        BranchKind::Sparse
                    } else {
                        BranchKind::Standard
                    };
                }
                _ => {
                    if self.semantic_branch_hold > 0 {
                        self.semantic_branch_hold -= 1;
                    } else {
                        self.auto_branch = wpm_branch;
                    }
                }
            },
            TypingSubMode::LlmCompose => {
                if self.semantic_branch_hold > 0 {
                    self.semantic_branch_hold -= 1;
                } else {
                    self.auto_branch = wpm_branch;
                }
            }
        }

        let eff_branch = self.effective_branch(sub_mode, active_branch);
        plan.active_branch = eff_branch;

        if ev.key_kind == KeyKind::Backspace {
            let target = (*self.last_melody_notes.iter().max().unwrap_or(&72)).clamp(36, 104);
            let retreat = target.saturating_sub(1).max(24);
            self.last_hit_ms = Some(now_ms);
            self.pause_phase = "flowing".to_string();
            self.voices_released = false;
            self.base_sustain = 0.68;
            self.current_sustain = 0.68;
            self.pedal_lift_until_ms = 0.0;
            self.backspace_gen = self.backspace_gen.wrapping_add(1);
            plan.sustain_immediate = Some(0.68);
            plan.release_right = true;
            plan.notes.push(TypingNoteRequest {
                hand: HandRole::Right,
                channel: self.last_melody_channel,
                midi: retreat,
                velocity: 52,
                delay_ms: 0.0,
            });
            plan.backspace_resolve = Some((retreat, target, self.backspace_gen));
            return plan;
        }

        let Some(std_steps) = self.steps_by_branch.get(&BranchKind::Standard) else {
            return plan;
        };
        if std_steps.is_empty() {
            return plan;
        }
        let total = std_steps.len();
        let cur_idx = self.step_index.min(total - 1);
        let play_idx = if ev.key_kind == KeyKind::Enter {
            let cur_m = std_steps[cur_idx].measure_index;
            (1..=total)
                .map(|off| (cur_idx + off) % total)
                .find(|&cand| std_steps[cand].measure_index != cur_m)
                .unwrap_or((cur_idx + 1) % total)
        } else {
            cur_idx
        };

        let step = self.resolve_step(play_idx, eff_branch);
        self.step_index = (play_idx + 1) % total;
        plan.new_measure_index = Some(step.measure_index);

        let m_root_rel = measures
            .iter()
            .find(|m| m.measure_index == step.measure_index)
            .map(|m| m.root_rel_pc)
            .unwrap_or(0);
        let fallback_root = 48 + ((home_tonic_pc + m_root_rel) % 12);
        let active_root = step
            .accomp_notes
            .iter()
            .copied()
            .min()
            .unwrap_or(self.last_chord_root_midi);

        let mut vel_scale: f32 = match self.auto_branch {
            BranchKind::Sparse => 0.84,
            BranchKind::Virtuoso => 1.14,
            _ => 1.0,
        };
        let mut vel_add: i16 = 0;
        let mut sus_add = 0.0f32;
        let mut sus_override: Option<f32> = None;
        let mut needs_lift = step.pedal_refresh;
        let mut lift_depth = 0.15f32;
        let mut add_bloom = eff_branch == BranchKind::Virtuoso || self.auto_branch == BranchKind::Virtuoso;
        let mut extra_bass: Option<u8> = None;
        let mut extra_colors: Vec<u8> = Vec::new();

        match ev.key_kind {
            KeyKind::Char | KeyKind::Space if ev.dwell_ms >= 130.0 => {
                vel_add += 14;
                sus_add += 0.14;
                self.long_dwell_key = ev.code.clone();
                if ev.key_kind == KeyKind::Space {
                    needs_lift = true;
                }
            }
            KeyKind::Space => {
                needs_lift = true;
                vel_scale *= 0.88;
                sus_override = Some(0.72);
            }
            KeyKind::Enter => {
                needs_lift = true;
                lift_depth = 0.18;
                vel_add += 8;
                sus_override = Some(0.82);
                extra_bass = Some(active_root.saturating_sub(12).max(24));
            }
            KeyKind::PunctComma => {
                vel_scale *= 0.78;
                needs_lift = true;
                lift_depth = 0.28;
                sus_override = Some(if sub_mode == TypingSubMode::SemanticVariation {
                    0.66
                } else {
                    0.62
                });
            }
            KeyKind::PunctPeriod => {
                needs_lift = true;
                lift_depth = 0.18;
                sus_override = Some(if sub_mode == TypingSubMode::SemanticVariation {
                    0.78
                } else {
                    0.74
                });
                let root = if step.accomp_notes.is_empty() {
                    fallback_root
                } else {
                    active_root
                };
                extra_bass = Some(root.saturating_sub(12).max(24));
            }
            KeyKind::PunctQuestion => {
                vel_add += if sub_mode == TypingSubMode::SemanticVariation {
                    12
                } else {
                    8
                };
                if sub_mode == TypingSubMode::SemanticVariation {
                    sus_add += 0.08;
                }
                let seventh = (fallback_root + if piece_is_minor { 10 } else { 11 } + 12).clamp(60, 86);
                let ninth = (fallback_root + 14 + 12).clamp(60, 86);
                extra_colors.push(seventh);
                extra_colors.push(ninth);
            }
            KeyKind::PunctExclaim => {
                vel_add += 22;
                add_bloom = true;
                sus_override = Some(0.85);
                extra_bass = Some(active_root.saturating_sub(12).max(24));
            }
            _ => {}
        }

        let pedal_scaled = 0.68 + step.pedal_depth.clamp(0.0, 1.0) * 0.14;
        let base_sustain = (sus_override.unwrap_or(pedal_scaled) + sus_add).clamp(0.55, 0.95);

        self.last_hit_ms = Some(now_ms);
        self.pause_phase = "flowing".to_string();
        self.voices_released = false;
        self.base_sustain = base_sustain;
        self.current_sustain = if needs_lift { lift_depth } else { base_sustain };
        self.pedal_lift_until_ms = if needs_lift { now_ms + 45.0 } else { 0.0 };
        self.backspace_gen = self.backspace_gen.wrapping_add(1);

        if !step.chord_symbol.is_empty() && step.chord_symbol != last_chord_symbol {
            plan.chord_symbol_changed = Some(step.chord_symbol.clone());
        }
        if !step.melody_notes.is_empty() {
            self.last_melody_notes = step.melody_notes.clone();
            if let Some(&ch) = step.melody_channels.first() {
                self.last_melody_channel = ch;
            }
        }
        if !step.accomp_notes.is_empty() {
            self.last_accomp_channel = step.accomp_channel;
        }
        self.last_chord_root_midi = if step.accomp_notes.is_empty() {
            fallback_root
        } else {
            active_root
        };

        if needs_lift {
            plan.sustain_immediate = Some(lift_depth);
            plan.sustain_restore_45ms = Some(base_sustain);
        } else {
            plan.sustain_immediate = Some(base_sustain);
        }

        let phrase_pos = (((step.measure_index % 4) as f32 * 4.0 + step.beat.max(0.0)) / 16.0)
            .clamp(0.0, 1.0);
        let iki_proxy = (12_000.0 / self.wpm_ema.max(30.0)).clamp(60.0, 900.0);

        let accomp_ch = if step.accomp_notes.is_empty() {
            self.last_accomp_channel
        } else {
            step.accomp_channel
        };
        let mut accomp: Vec<(u8, u8, u8)> = Vec::new();
        if let Some(bass) = extra_bass
            && (21..=108).contains(&bass)
        {
            let v = PhraseArcShaper::shape_velocity(
                &PhraseVelocityContext {
                    base_velocity: 84,
                    phrase_pos,
                    beat_in_measure: step.beat,
                    finger_count: 1,
                    iki_ms: iki_proxy,
                    velocity_proxy: vel_scale.clamp(0.4, 1.0),
                    role: VoiceRole::BassAnchor,
                },
                phrase_cfg,
            );
            accomp.push((bass, ((v as i16 + vel_add).clamp(24, 127)) as u8, accomp_ch));
        }
        for (i, &midi) in step.accomp_notes.iter().enumerate() {
            if (21..=108).contains(&midi) && !accomp.iter().any(|x| x.0 == midi) {
                let raw = step.accomp_vels.get(i).copied().unwrap_or(74);
                let shaped = PhraseArcShaper::shape_velocity(
                    &PhraseVelocityContext {
                        base_velocity: raw,
                        phrase_pos,
                        beat_in_measure: step.beat,
                        finger_count: 1,
                        iki_ms: iki_proxy,
                        velocity_proxy: vel_scale.clamp(0.4, 1.0),
                        role: if i == 0 {
                            VoiceRole::BassAnchor
                        } else {
                            VoiceRole::Accompaniment
                        },
                    },
                    phrase_cfg,
                );
                let v = ((shaped as f32 * vel_scale).round() as i16 + vel_add).clamp(24, 127) as u8;
                accomp.push((midi, v, step.accomp_channel));
            }
        }
        accomp.sort_by_key(|x| x.0);

        if !accomp.is_empty() {
            plan.release_left = true;
            let spread = step.arpeggio_spread_ms.clamp(16.0, 35.0);
            for (i, (midi, vel, ch)) in accomp.iter().enumerate() {
                plan.notes.push(TypingNoteRequest {
                    hand: HandRole::Left,
                    channel: *ch,
                    midi: *midi,
                    velocity: *vel,
                    delay_ms: if i == 0 { 0.0 } else { i as f64 * spread as f64 },
                });
            }
        }

        let mut melody: Vec<(u8, u8, u8)> = Vec::new();
        for (i, &midi) in step.melody_notes.iter().enumerate() {
            if (21..=108).contains(&midi) {
                let raw = step.melody_vels.get(i).copied().unwrap_or(84);
                let ch = step
                    .melody_channels
                    .get(i)
                    .copied()
                    .unwrap_or(self.last_melody_channel);
                melody.push((midi, raw, ch));
            }
        }
        if add_bloom
            && let Some(&(top, top_v, top_ch)) = melody.iter().max_by_key(|x| x.0)
            && matches!(top_ch, 0 | 3 | 5 | 6 | 10 | 11 | 12)
        {
            if top + 12 <= 108 && !melody.iter().any(|x| x.0 == top + 12 && x.2 == top_ch) {
                melody.push((top + 12, (top_v as f32 * 0.90) as u8, top_ch));
            }
            for &o in step.ornament_notes.iter().take(1) {
                if (21..=108).contains(&o) && !melody.iter().any(|x| x.0 == o && x.2 == top_ch) {
                    melody.push((o, 72, top_ch));
                }
            }
        }
        let color_ch = melody
            .first()
            .map(|x| x.2)
            .unwrap_or(self.last_melody_channel);
        for c in extra_colors {
            if !melody.iter().any(|x| x.0 == c) && !accomp.iter().any(|x| x.0 == c) {
                melody.push((c, 66, color_ch));
            }
        }

        if !melody.is_empty() {
            plan.release_right = true;
            let top_midi = melody.iter().map(|x| x.0).max().unwrap_or(melody[0].0);
            for (midi, raw, ch) in melody {
                let role = if midi == top_midi {
                    VoiceRole::MelodyTop
                } else {
                    VoiceRole::MelodyInner
                };
                let shaped = PhraseArcShaper::shape_velocity(
                    &PhraseVelocityContext {
                        base_velocity: raw,
                        phrase_pos,
                        beat_in_measure: step.beat,
                        finger_count: if add_bloom { 2 } else { 1 },
                        iki_ms: iki_proxy,
                        velocity_proxy: vel_scale.clamp(0.4, 1.0),
                        role,
                    },
                    phrase_cfg,
                );
                let final_vel =
                    ((shaped as f32 * vel_scale).round() as i16 + vel_add).clamp(28, 127) as u8;
                plan.notes.push(TypingNoteRequest {
                    hand: HandRole::Right,
                    channel: ch,
                    midi,
                    velocity: final_vel,
                    delay_ms: 0.0,
                });
            }
        }

        plan
    }

    pub fn tick_envelope(
        &mut self,
        now_ms: f64,
        hold_sec: f32,
        raw_fade_sec: f32,
        user_blend: &mut InstrumentBlend,
        target_blend: &InstrumentBlend,
    ) -> TypingEnvelopePlan {
        let mut plan = TypingEnvelopePlan::default();

        let mut diff = 0.0f32;
        for ch in 0u8..16 {
            diff += (user_blend.gain_for_channel(ch) - target_blend.gain_for_channel(ch)).abs();
        }
        if diff > 0.004 {
            let a = 0.16;
            for ch in 0u8..16 {
                let u = user_blend.gain_for_channel(ch);
                let t = target_blend.gain_for_channel(ch);
                if (u - t).abs() > 0.0005 || user_blend.channel_gains.contains_key(&ch) || target_blend.channel_gains.contains_key(&ch) {
                    user_blend.set_channel_gain(ch, u + (t - u) * a);
                }
            }
        }

        let flow_window = (hold_sec * 0.6).clamp(0.08, 0.28);
        let fade_end_sec = if raw_fade_sec > hold_sec + 0.05 {
            raw_fade_sec
        } else {
            hold_sec + raw_fade_sec.max(0.15)
        };

        let prev_phase = self.pause_phase.clone();
        let prev_sus = self.current_sustain;

        if let Some(last_hit_ms) = self.last_hit_ms {
            let elapsed = ((now_ms - last_hit_ms) / 1000.0).max(0.0) as f32;
            if elapsed <= flow_window {
                self.pause_phase = "flowing".to_string();
                self.current_sustain = if now_ms < self.pedal_lift_until_ms {
                    0.15
                } else {
                    self.base_sustain
                };
            } else if elapsed <= hold_sec {
                self.pause_phase = "sustaining".to_string();
                self.current_sustain = if now_ms < self.pedal_lift_until_ms {
                    0.15
                } else {
                    self.base_sustain
                };
                if prev_sus < self.current_sustain - 0.005 && now_ms >= self.pedal_lift_until_ms {
                    plan.sustain_cc64 = Some(self.current_sustain);
                }
            } else if elapsed <= fade_end_sec {
                self.pause_phase = "fading".to_string();
                if !self.voices_released {
                    self.voices_released = true;
                    plan.release_notes_drop_pedal = Some(false);
                }
                let prog =
                    ((elapsed - hold_sec) / (fade_end_sec - hold_sec).max(0.05)).clamp(0.0, 1.0);
                self.current_sustain = self.base_sustain * (1.0 - prog);
                if (self.current_sustain - prev_sus).abs() >= 0.005 || prev_phase != "fading" {
                    plan.sustain_cc64 = Some(self.current_sustain);
                }
            } else {
                self.pause_phase = "idle".to_string();
                self.current_sustain = 0.0;
                if !self.voices_released {
                    self.voices_released = true;
                    plan.release_notes_drop_pedal = Some(true);
                } else if prev_phase != "idle" || prev_sus > 0.001 {
                    plan.sustain_cc64 = Some(0.0);
                }
                if elapsed > fade_end_sec + 0.8 && self.wpm_ema > 0.0 {
                    self.wpm_ema *= 0.94;
                    if self.wpm_ema < 1.0 {
                        self.wpm_ema = 0.0;
                    }
                }
            }
        } else {
            self.pause_phase = "idle".to_string();
            self.current_sustain = 0.0;
        }

        let target_boost = if self.pause_phase != "idle" && self.auto_branch == BranchKind::Virtuoso
        {
            0.35
        } else {
            0.0
        };
        if self.strings_boost < target_boost {
            self.strings_boost = (self.strings_boost + 0.025).min(target_boost);
        } else if self.strings_boost > target_boost {
            self.strings_boost = (self.strings_boost - 0.015).max(target_boost);
        }
        if (self.strings_boost - self.last_applied_strings_boost).abs() > 0.005 || diff > 0.004 {
            self.last_applied_strings_boost = self.strings_boost;
            plan.blend_override = Some(Self::effective_blend(user_blend, self.strings_boost));
        }

        plan
    }

    pub fn effective_blend(base: &InstrumentBlend, strings_boost: f32) -> InstrumentBlend {
        if strings_boost <= 0.001 {
            return base.clone();
        }
        let mut out = base.clone();
        let boosted = out.strings.max((out.strings + strings_boost).min(1.5));
        out.set_channel_gain(1, boosted);
        out
    }

    fn resolve_step(&self, index: usize, branch: BranchKind) -> TypingStep {
        let std_steps = &self.steps_by_branch[&BranchKind::Standard];
        let base = &std_steps[index];
        if branch == BranchKind::Standard {
            return base.clone();
        }
        if let Some(br_steps) = self.steps_by_branch.get(&branch) {
            if br_steps.len() == std_steps.len() {
                return br_steps[index].clone();
            }
            if let Some(matched) = br_steps
                .iter()
                .filter(|s| s.measure_index == base.measure_index)
                .min_by(|a, b| {
                    (a.beat - base.beat)
                        .abs()
                        .partial_cmp(&(b.beat - base.beat).abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                return matched.clone();
            }
        }
        base.clone()
    }
}

fn flatten_typing_steps(measures: &[CompiledMeasure], branch: BranchKind) -> Vec<TypingStep> {
    let mut steps = Vec::new();
    let mut prev_chord = String::new();

    for m in measures {
        let Some(arr) = m
            .branches
            .get(&branch)
            .or_else(|| m.branches.get(&BranchKind::Standard))
            .or_else(|| m.branches.values().next())
        else {
            continue;
        };
        let chord_sym = if arr.chord_symbol.is_empty() {
            m.chord_symbol.clone()
        } else {
            arr.chord_symbol.clone()
        };
        let mut lefts = arr.left_events.clone();
        lefts.sort_by(|a, b| a.beat.partial_cmp(&b.beat).unwrap_or(std::cmp::Ordering::Equal));
        let mut rights = arr.right_events.clone();
        rights.sort_by(|a, b| a.beat.partial_cmp(&b.beat).unwrap_or(std::cmp::Ordering::Equal));

        let mut used_left = vec![false; lefts.len()];
        let mut raw_steps: Vec<TypingStep> = Vec::new();

        let mut r_idx = 0usize;
        while r_idx < rights.len() {
            let group_beat = rights[r_idx].beat;
            let mut group_end = r_idx + 1;
            while group_end < rights.len() && (rights[group_end].beat - group_beat).abs() <= 0.02 {
                group_end += 1;
            }

            let mut best_idx: Option<usize> = None;
            let mut best_dist = 0.351f32;
            for (li, le) in lefts.iter().enumerate() {
                if used_left[li] {
                    continue;
                }
                let dist = (le.beat - group_beat).abs();
                if dist <= 0.35 && dist < best_dist {
                    best_dist = dist;
                    best_idx = Some(li);
                }
            }
            let matched_left = best_idx.map(|idx| {
                used_left[idx] = true;
                &lefts[idx]
            });

            let mut mel_notes = Vec::new();
            let mut mel_vels = Vec::new();
            let mut mel_channels = Vec::new();
            let mut orn_notes = Vec::new();
            let mut max_dur = matched_left.map(|l| l.duration_beats).unwrap_or(0.5);

            for re in &rights[r_idx..group_end] {
                max_dur = max_dur.max(re.duration_beats);
                for (i, &n) in re.notes.iter().enumerate() {
                    if (21..=108).contains(&n) {
                        mel_notes.push(n);
                        mel_vels.push(re.velocities.get(i).copied().unwrap_or(84));
                        mel_channels.push(re.channel.min(15));
                    }
                }
                for &o in &re.ornament_notes {
                    if !orn_notes.contains(&o) {
                        orn_notes.push(o);
                    }
                }
            }

            let mut acc_pairs: Vec<(u8, u8)> = matched_left
                .map(|l| {
                    l.notes
                        .iter()
                        .enumerate()
                        .filter(|(_, n)| (21..=108).contains(*n))
                        .map(|(i, &n)| (n, l.velocities.get(i).copied().unwrap_or(74)))
                        .collect()
                })
                .unwrap_or_default();
            acc_pairs.sort_by_key(|p| p.0);
            let acc_notes: Vec<u8> = acc_pairs.iter().map(|p| p.0).collect();
            let acc_vels: Vec<u8> = acc_pairs.iter().map(|p| p.1).collect();
            let accomp_channel = matched_left.map(|l| l.channel.min(15)).unwrap_or(0);

            if !mel_notes.is_empty() || !acc_notes.is_empty() {
                raw_steps.push(TypingStep {
                    measure_index: m.measure_index,
                    beat: group_beat,
                    melody_notes: mel_notes,
                    melody_vels: mel_vels,
                    melody_channels: mel_channels,
                    accomp_notes: acc_notes,
                    accomp_vels: acc_vels,
                    accomp_channel,
                    arpeggio_spread_ms: matched_left
                        .map(|l| l.arpeggio_spread_ms)
                        .unwrap_or(if branch == BranchKind::Virtuoso { 20.0 } else { 26.0 }),
                    pedal_depth: matched_left.map(|l| l.pedal_depth).unwrap_or(0.72),
                    pedal_refresh: false,
                    duration_beats: max_dur,
                    chord_symbol: chord_sym.clone(),
                    ornament_notes: orn_notes,
                });
            }

            r_idx = group_end;
        }

        for (li, le) in lefts.iter().enumerate() {
            if used_left[li] {
                continue;
            }
            let mut acc_pairs: Vec<(u8, u8)> = le
                .notes
                .iter()
                .enumerate()
                .filter(|(_, n)| (21..=108).contains(*n))
                .map(|(i, &n)| (n, le.velocities.get(i).copied().unwrap_or(74)))
                .collect();
            acc_pairs.sort_by_key(|p| p.0);
            if acc_pairs.is_empty() {
                continue;
            }
            let acc_notes: Vec<u8> = acc_pairs.iter().map(|p| p.0).collect();
            let acc_vels: Vec<u8> = acc_pairs.iter().map(|p| p.1).collect();
            raw_steps.push(TypingStep {
                measure_index: m.measure_index,
                beat: le.beat,
                melody_notes: Vec::new(),
                melody_vels: Vec::new(),
                melody_channels: Vec::new(),
                accomp_notes: acc_notes,
                accomp_vels: acc_vels,
                accomp_channel: le.channel.min(15),
                arpeggio_spread_ms: le.arpeggio_spread_ms,
                pedal_depth: le.pedal_depth,
                pedal_refresh: false,
                duration_beats: le.duration_beats,
                chord_symbol: chord_sym.clone(),
                ornament_notes: Vec::new(),
            });
        }

        raw_steps.sort_by(|a, b| {
            a.beat
                .partial_cmp(&b.beat)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.melody_notes.is_empty().cmp(&b.melody_notes.is_empty()))
        });

        let mut refreshed_in_measure = false;
        for mut rs in raw_steps {
            let chord_changed = !chord_sym.is_empty() && chord_sym != prev_chord;
            let refresh = !rs.accomp_notes.is_empty() && (chord_changed || !refreshed_in_measure);
            if refresh {
                refreshed_in_measure = true;
                if !chord_sym.is_empty() {
                    prev_chord = chord_sym.clone();
                }
            }
            rs.pedal_refresh = refresh;
            steps.push(rs);
        }
    }

    steps
}
