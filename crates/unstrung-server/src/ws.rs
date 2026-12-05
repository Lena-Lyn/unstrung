use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use futures_util::{SinkExt, StreamExt};
use unstrung_protocol::{
    ApiErrorPayload, HummingAction, WsClientMessage, WsServerMessage,
};
use tokio::sync::broadcast;
use tracing::{debug, warn};

use crate::error::ServerError;
use crate::runtime::{UnstrungRuntime, monotonic_ms};

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    State(runtime): State<UnstrungRuntime>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_socket(socket, runtime))
}

async fn handle_socket(socket: WebSocket, runtime: UnstrungRuntime) {
    let (mut sender, mut receiver) = socket.split();
    let mut broadcast_rx = runtime.ws_sender().subscribe();

    let active_piece_id = {
        let cond = runtime.conductor().lock();
        let pid = cond.piece_id().trim().to_string();
        if pid.is_empty() { None } else { Some(pid) }
    };

    let hello = WsServerMessage::Hello {
        version: runtime.version().to_string(),
        locale: runtime.locale(),
        active_piece_id,
    };
    if send_ws_json(&mut sender, &hello).await.is_err() {
        return;
    }

    let status = WsServerMessage::Status {
        audio: runtime.audio().status(),
        llm_configured: runtime.llm_provider().is_configured(),
        gpu_worker_configured: runtime.gpu_client().is_configured(),
    };
    if send_ws_json(&mut sender, &status).await.is_err() {
        return;
    }

    let hw_status = WsServerMessage::HardwareStatus(runtime.hardware().snapshot_status());
    if send_ws_json(&mut sender, &hw_status).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            recv_msg = receiver.next() => {
                match recv_msg {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<WsClientMessage>(&text) {
                            Ok(client_msg) => {
                                if let Some(reply) = handle_client_message(&runtime, client_msg).await
                                    && send_ws_json(&mut sender, &reply).await.is_err()
                                {
                                    break;
                                }
                            }
                            Err(err) => {
                                let err_msg = WsServerMessage::Error(
                                    ApiErrorPayload::new(
                                        "WS_INVALID_MESSAGE",
                                        "Invalid WebSocket message JSON",
                                    )
                                    .with_detail(err.to_string()),
                                );
                                if send_ws_json(&mut sender, &err_msg).await.is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if sender.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(_)) => {}
                    Some(Err(err)) => {
                        debug!(error = %err, "WebSocket read error");
                        break;
                    }
                }
            }
            bcast = broadcast_rx.recv() => {
                match bcast {
                    Ok(server_msg) => {
                        if send_ws_json(&mut sender, &server_msg).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        warn!(skipped, "WebSocket client lagged behind broadcast stream");
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn send_ws_json(
    sender: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    msg: &WsServerMessage,
) -> Result<(), ()> {
    let Ok(json) = serde_json::to_string(msg) else {
        return Ok(());
    };
    sender.send(Message::Text(json.into())).await.map_err(|_| ())
}

async fn handle_client_message(
    runtime: &UnstrungRuntime,
    msg: WsClientMessage,
) -> Option<WsServerMessage> {
    let now_ms = monotonic_ms();
    match msg {
        WsClientMessage::Ping => Some(WsServerMessage::Pong),

        WsClientMessage::RawKeyEvent(ev) => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.handle_key_event(&ev, now_ms)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::RawMouseBaton(baton) => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.handle_mouse_baton(&baton, now_ms)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::RawGamepadState(gp) => {
            runtime.conductor().lock().handle_gamepad(&gp, now_ms);
            None
        }

        WsClientMessage::AnalogForce(sample) => {
            runtime.handle_analog_force(sample);
            None
        }

        WsClientMessage::DirectNote {
            channel,
            midi,
            velocity,
            is_note_on,
        } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_direct_note(channel, midi, velocity, is_note_on, now_ms)
            };
            match res {
                Ok(output) => {
                    runtime.apply_conductor_output(output);
                    None
                }
                Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
            }
        }

        WsClientMessage::PitchBend { channel, value } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_pitch_bend(channel, value, now_ms)
            };
            match res {
                Ok(output) => {
                    runtime.apply_conductor_output(output);
                    None
                }
                Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
            }
        }

        WsClientMessage::SetConductorConfig { config } => {
            let breath_res = runtime
                .audio()
                .set_mic_breath_enabled(config.mic_breath_enabled);
            let hid_active = runtime.sync_global_keyboard_capture(config.global_keyboard_capture);
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.set_global_hid_active(hid_active);
                cond.set_config(config, now_ms)
            };
            runtime.apply_conductor_output(output);
            breath_res
                .err()
                .map(|err| WsServerMessage::Error(ServerError::from(err).to_api_payload()))
        }

        WsClientMessage::SetInstrumentBlend { blend } => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.set_instrument_blend(blend)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::SetChannelGains { gains } => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.set_channel_gains(gains)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::TriggerChordPad {
            root_rel_pc,
            quality,
            velocity,
            is_note_on,
        } => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.trigger_chord_pad(root_rel_pc, &quality, velocity, is_note_on, now_ms)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::PhaseWheel { delta, velocity } => {
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.handle_phase_wheel(delta, velocity, now_ms)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::SetActiveBranch { branch, vamp_hold } => {
            runtime
                .conductor()
                .lock()
                .set_active_branch(branch, Some(vamp_hold));
            None
        }

        WsClientMessage::SelectPiece { piece_id } => match runtime.store().get_piece(&piece_id) {
            Ok(piece) => {
                let output = runtime.conductor().lock().load_piece(piece);
                runtime.apply_conductor_output(output);
                None
            }
            Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
        },

        WsClientMessage::Transport {
            action,
            measure_index,
        } => {
            if matches!(
                action,
                unstrung_protocol::TransportAction::SeekMeasure
                    | unstrung_protocol::TransportAction::Reset
                    | unstrung_protocol::TransportAction::Pause
            ) {
                runtime.finalize_active_phrase_take();
            }
            let output = {
                let mut cond = runtime.conductor().lock();
                cond.transport(action, measure_index, now_ms)
            };
            runtime.apply_conductor_output(output);
            None
        }

        WsClientMessage::ActionRecord { action } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_record_action(action, now_ms)
            };
            match res {
                Ok(output) => {
                    runtime.apply_conductor_output(output);
                    None
                }
                Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
            }
        }

        WsClientMessage::HummingCapture { action } => match action {
            HummingAction::Start => match runtime.audio().start_humming_capture() {
                Ok(status) => {
                    let _ = runtime
                        .ws_sender()
                        .send(WsServerMessage::HummingStatus(status));
                    None
                }
                Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
            },
            HummingAction::Stop => match runtime.audio().stop_humming_capture() {
                Ok((mut status, wav_bytes)) => {
                    let capture_id = runtime.record_humming_wav(wav_bytes);
                    status.capture_id = Some(capture_id);
                    let _ = runtime
                        .ws_sender()
                        .send(WsServerMessage::HummingStatus(status));
                    None
                }
                Err(err) => Some(WsServerMessage::Error(ServerError::from(err).to_api_payload())),
            },
            HummingAction::Discard => {
                runtime.audio().discard_humming_capture();
                let status = runtime.audio().humming_status();
                let _ = runtime
                    .ws_sender()
                    .send(WsServerMessage::HummingStatus(status));
                None
            }
        },

        WsClientMessage::UpdateBranchCache {
            piece_id,
            measure_index,
            branches,
        } => {
            let ok = runtime
                .conductor()
                .lock()
                .update_branch_cache(&piece_id, measure_index, branches);
            if !ok {
                Some(WsServerMessage::Error(ApiErrorPayload::new(
                    "BRANCH_CACHE_MISS",
                    format!("Could not update branch cache for piece '{piece_id}' measure {measure_index}."),
                )))
            } else {
                None
            }
        }

        WsClientMessage::AppendComposedMeasures {
            piece_id,
            measures,
            recommended_branch,
            instrument_blend,
            mood_label,
        } => {
            let ok = runtime.conductor().lock().append_composed_measures(
                &piece_id,
                measures,
                recommended_branch,
                instrument_blend,
                &mood_label,
            );
            if !ok {
                Some(WsServerMessage::Error(ApiErrorPayload::new(
                    "APPEND_MEASURES_REJECTED",
                    format!("Active piece did not match '{piece_id}'."),
                )))
            } else {
                None
            }
        }
    }
}
