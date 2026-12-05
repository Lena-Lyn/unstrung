use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use unstrung_protocol::{
    ActionEvent, ActionSequence, AnalogHardwareFrame, AnalogInputSource, BranchKind, ConcertPiece,
    ControlFrame, HandRole, HardwareInputStatus, UnstrungActFile, UnstrungConfig, MarwWeights,
    PieceSummary, StyleFingerprint, WsServerMessage,
};
use unstrung_providers::{LoadedConfig, PieceVersionInfo};
use unstrung_server::UnstrungRuntime;
use unstrung_theory::export_piece_to_midi;
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use uuid::Uuid;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("unstrung_srv_test_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_loaded_config(tmp_dir: &Path) -> LoadedConfig {
    let seed_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire");
    let mut config = UnstrungConfig::default();
    config.server.bind_addr = "127.0.0.1:0".to_string();
    config.server.osc_bind_addr = String::new();
    config.storage.data_dir = tmp_dir.join("data").to_string_lossy().into_owned();
    config.storage.repertoire_seed_dir = seed_dir.to_string_lossy().into_owned();
    config.storage.soundbank_dir = tmp_dir.join("soundbanks").to_string_lossy().into_owned();
    let user_cfg_path = tmp_dir.join("config.toml");

    LoadedConfig {
        config,
        loaded_paths: vec![],
        user_config_path: Some(user_cfg_path.clone()),
        save_target_path: Some(user_cfg_path),
    }
}

fn http_client() -> Client {
    Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

async fn drain_http_request(sock: &mut TcpStream) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = sock.read(&mut tmp).await.unwrap();
        if n == 0 {
            return;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end]);
    let content_len = headers
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            if k.trim().eq_ignore_ascii_case("content-length") {
                v.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = sock.read(&mut tmp).await.unwrap();
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

struct TestWsClient {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl TestWsClient {
    async fn connect(addr: SocketAddr) -> Self {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET /ws HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();

        let mut buf = Vec::new();
        let mut tmp = [0u8; 2048];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF during WS handshake");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]);
        assert!(
            headers.contains("101 Switching Protocols"),
            "WS handshake failed: {headers}"
        );
        buf.drain(0..header_end);
        Self { stream, buf }
    }

    async fn read_exact_buffered(&mut self, len: usize) -> Vec<u8> {
        let mut tmp = [0u8; 4096];
        while self.buf.len() < len {
            let n = tokio::time::timeout(Duration::from_secs(5), self.stream.read(&mut tmp))
                .await
                .expect("timed out waiting for WS bytes")
                .unwrap();
            assert!(n > 0, "unexpected WS EOF");
            self.buf.extend_from_slice(&tmp[..n]);
        }
        self.buf.drain(0..len).collect()
    }

    async fn recv_server_msg(&mut self) -> WsServerMessage {
        loop {
            let h = self.read_exact_buffered(2).await;
            let opcode = h[0] & 0x0F;
            let masked = (h[1] & 0x80) != 0;
            let len7 = (h[1] & 0x7F) as u64;
            let payload_len = match len7 {
                126 => {
                    let b = self.read_exact_buffered(2).await;
                    u16::from_be_bytes([b[0], b[1]]) as usize
                }
                127 => {
                    let b = self.read_exact_buffered(8).await;
                    u64::from_be_bytes(b.try_into().unwrap()) as usize
                }
                n => n as usize,
            };
            let mask_key = if masked {
                Some(self.read_exact_buffered(4).await)
            } else {
                None
            };
            let mut payload = self.read_exact_buffered(payload_len).await;
            if let Some(key) = mask_key {
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte ^= key[i % 4];
                }
            }
            if opcode == 0x8 {
                panic!("unexpected WS close frame");
            }
            if opcode == 0x9 || opcode == 0xA {
                continue;
            }
            let text = String::from_utf8(payload).unwrap();
            return serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("failed decoding WsServerMessage '{text}': {e}"));
        }
    }

    async fn send_text(&mut self, text: &str) {
        let bytes = text.as_bytes();
        let mut frame = Vec::with_capacity(bytes.len() + 14);
        frame.push(0x81);
        if bytes.len() <= 125 {
            frame.push(0x80 | (bytes.len() as u8));
        } else if bytes.len() <= u16::MAX as usize {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
        } else {
            frame.push(0x80 | 127);
            frame.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
        }
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        frame.extend_from_slice(&mask);
        for (i, &b) in bytes.iter().enumerate() {
            frame.push(b ^ mask[i % 4]);
        }
        self.stream.write_all(&frame).await.unwrap();
    }
}

#[tokio::test]
async fn health_config_repertoire_midi_import_styles_and_recording_export() {
    let tmp = TempDirGuard::new();
    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, None)
        .await
        .unwrap();
    let base = format!("http://{}", server.addr());
    let client = http_client();

    // 1. Health & initial seeded repertoire
    let health: serde_json::Value = client
        .get(format!("{base}/api/v1/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["llmConfigured"], false);
    assert_eq!(health["gpuWorkerConfigured"], false);
    assert!(health["activePieceId"].as_str().is_some());

    // 2. Config GET/PUT with secret redaction & preservation
    let cfg_env: serde_json::Value = client
        .get(format!("{base}/api/v1/config"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let mut updated_cfg: UnstrungConfig = serde_json::from_value(cfg_env["config"].clone()).unwrap();
    updated_cfg.llm.api_key = "top-secret-llm-key".to_string();
    let put_resp: serde_json::Value = client
        .put(format!("{base}/api/v1/config"))
        .json(&updated_cfg)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(put_resp["config"]["llm"]["api_key"], "***REDACTED***");

    // Submitting redacted config back preserves raw secret inside runtime.
    let redacted_cfg: UnstrungConfig = serde_json::from_value(put_resp["config"].clone()).unwrap();
    client
        .put(format!("{base}/api/v1/config"))
        .json(&redacted_cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert_eq!(
        server.runtime().config_snapshot().llm.api_key,
        "top-secret-llm-key"
    );

    // 3. Repertoire filter, PATCH, version save/restore
    let pieces: Vec<PieceSummary> = client
        .get(format!("{base}/api/v1/repertoire"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        pieces.len() >= 4,
        "expected at least 4 seeded repertoire pieces, got {}",
        pieces.len()
    );

    let filtered: Vec<PieceSummary> = client
        .get(format!("{base}/api/v1/repertoire?q=beethoven&key=1"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].id, "moonlight_sonata");

    let patched: ConcertPiece = client
        .patch(format!("{base}/api/v1/repertoire/canon_variation"))
        .json(&serde_json::json!({ "favorite": true, "title": "Canon Edited" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(patched.favorite);
    assert_eq!(patched.title, "Canon Edited");

    let ver: PieceVersionInfo = client
        .post(format!("{base}/api/v1/repertoire/canon_variation/versions"))
        .json(&serde_json::json!({ "action": "save", "label": "Before Change" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ver.label, "Before Change");

    client
        .patch(format!("{base}/api/v1/repertoire/canon_variation"))
        .json(&serde_json::json!({ "title": "Canon Mutated" }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let restored: ConcertPiece = client
        .post(format!("{base}/api/v1/repertoire/canon_variation/versions"))
        .json(&serde_json::json!({ "action": "restore", "versionId": ver.version_id }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(restored.title, "Canon Edited");

    // 4. MIDI import from real exported MIDI bytes + delete
    let midi_bytes = export_piece_to_midi(&restored).unwrap();
    let midi_form = Form::new()
        .text("title", "Imported Canon MIDI")
        .part("file", Part::bytes(midi_bytes.clone()).file_name("canon.mid"));
    let imported_resp = client
        .post(format!("{base}/api/v1/repertoire/import-midi"))
        .multipart(midi_form)
        .send()
        .await
        .unwrap();
    assert_eq!(imported_resp.status(), 201);
    let imported: ConcertPiece = imported_resp.json().await.unwrap();
    assert_eq!(imported.title, "Imported Canon MIDI");
    assert!(!imported.measures.is_empty());

    let del_resp = client
        .delete(format!("{base}/api/v1/repertoire/{}", imported.id))
        .send()
        .await
        .unwrap();
    assert_eq!(del_resp.status(), 204);
    let missing_resp = client
        .get(format!("{base}/api/v1/repertoire/{}", imported.id))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), 404);

    // 5. Symbolic MIDI style learning + listing + delete
    let style_form = Form::new()
        .text("name", "Baroque Cycle")
        .part("files", Part::bytes(midi_bytes).file_name("canon.mid"));
    let style_resp = client
        .post(format!("{base}/api/v1/styles/learn-midi"))
        .multipart(style_form)
        .send()
        .await
        .unwrap();
    assert_eq!(style_resp.status(), 201);
    let style: StyleFingerprint = style_resp.json().await.unwrap();
    assert_eq!(style.name, "Baroque Cycle");

    let styles: Vec<StyleFingerprint> = client
        .get(format!("{base}/api/v1/styles"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(styles.len(), 1);

    client
        .delete(format!("{base}/api/v1/styles/{}", style.id))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // 6. Recording import + export-midi
    let seq = ActionSequence {
        schema_version: 4,
        piece_id: "canon_variation".to_string(),
        title: "Test Performance".to_string(),
        bpm: 80.0,
        duration_ms: 900.0,
        events: vec![
            ActionEvent {
                timestamp_ms: 0.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 62,
                velocity: 84,
                is_note_on: true,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
            ActionEvent {
                timestamp_ms: 500.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 62,
                velocity: 0,
                is_note_on: false,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
        ],
        controls: vec![ControlFrame {
            timestamp_ms: 0.0,
            channel: 0,
            cc: 64,
            value: 0.8,
        }],
    };
    client
        .post(format!("{base}/api/v1/recording/import"))
        .json(&seq)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let exported = client
        .get(format!("{base}/api/v1/recording/export-midi"))
        .send()
        .await
        .unwrap();
    assert_eq!(exported.status(), 200);
    let exported_bytes = exported.bytes().await.unwrap();
    assert_eq!(&exported_bytes[0..4], b"MThd");

    server.shutdown().await;
}

#[tokio::test]
async fn fail_fast_503_and_501_when_providers_unconfigured_or_capability_missing() {
    let tmp = TempDirGuard::new();
    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, None)
        .await
        .unwrap();
    let base = format!("http://{}", server.addr());
    let client = http_client();

    // Unconfigured LLM -> 503 PROVIDER_NOT_CONFIGURED
    let probe_resp = client
        .post(format!("{base}/api/v1/llm/probe"))
        .json(&serde_json::json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(probe_resp.status(), 503);
    let probe_err: serde_json::Value = probe_resp.json().await.unwrap();
    assert_eq!(probe_err["code"], "PROVIDER_NOT_CONFIGURED");

    let branch_resp = client
        .post(format!("{base}/api/v1/llm/branches"))
        .json(&serde_json::json!({ "pieceId": "canon_variation", "measureIndex": 0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(branch_resp.status(), 503);

    // Unconfigured GPU worker -> 503 PROVIDER_NOT_CONFIGURED
    let cap_resp = client
        .get(format!("{base}/api/v1/gpu-worker/capabilities"))
        .send()
        .await
        .unwrap();
    assert_eq!(cap_resp.status(), 503);
    let cap_err: serde_json::Value = cap_resp.json().await.unwrap();
    assert_eq!(cap_err["code"], "PROVIDER_NOT_CONFIGURED");

    // Mock GPU worker returning 501 CAPABILITY_NOT_INSTALLED -> server propagates 501 + actionHint
    let mock_gpu = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_gpu.local_addr().unwrap();
    let mock_task = tokio::spawn(async move {
        let (mut sock, _) = mock_gpu.accept().await.unwrap();
        drain_http_request(&mut sock).await;
        let body = r#"{"code":"CAPABILITY_NOT_INSTALLED","capability":"separator","message":"demucs not installed","installHint":"uv pip install demucs"}"#;
        let resp = format!(
            "HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
        let _ = sock.shutdown().await;
    });

    let mut cfg = server.runtime().config_snapshot();
    cfg.gpu_worker.endpoint = format!("http://{mock_addr}");
    client
        .put(format!("{base}/api/v1/config"))
        .json(&cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let sep_form = Form::new().part("file", Part::bytes(vec![1, 2, 3, 4]).file_name("song.wav"));
    let sep_resp = client
        .post(format!("{base}/api/v1/audio/import-separate"))
        .multipart(sep_form)
        .send()
        .await
        .unwrap();
    assert_eq!(sep_resp.status(), 501);
    let sep_err: serde_json::Value = sep_resp.json().await.unwrap();
    assert_eq!(sep_err["code"], "CAPABILITY_NOT_INSTALLED");
    assert_eq!(sep_err["actionHint"], "uv pip install demucs");

    mock_task.await.unwrap();
    server.shutdown().await;
}

#[tokio::test]
async fn websocket_roundtrip_emits_hello_action_events_and_telemetry_and_marw_calibration() {
    let tmp = TempDirGuard::new();
    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, None)
        .await
        .unwrap();
    let addr = server.addr();
    let base = format!("http://{addr}");
    let client = http_client();

    let mut ws = TestWsClient::connect(addr).await;

    // 1. Initial hello + status
    match ws.recv_server_msg().await {
        WsServerMessage::Hello {
            active_piece_id, ..
        } => {
            assert!(active_piece_id.is_some());
        }
        other => panic!("expected Hello, got {other:?}"),
    }
    match ws.recv_server_msg().await {
        WsServerMessage::Status { .. } => {}
        other => panic!("expected Status, got {other:?}"),
    }
    match ws.recv_server_msg().await {
        WsServerMessage::HardwareStatus(_) => {}
        other => panic!("expected HardwareStatus on WS connect, got {other:?}"),
    }

    // 2. Ping -> Pong
    ws.send_text(r#"{"type":"ping"}"#).await;
    match ws.recv_server_msg().await {
        WsServerMessage::Pong => {}
        other => panic!("expected Pong, got {other:?}"),
    }

    // 3. Select piece + raw_key_event -> ActionEvent + Telemetry
    ws.send_text(r#"{"type":"select_piece","pieceId":"canon_variation"}"#)
        .await;
    ws.send_text(
        r#"{"type":"raw_key_event","action":"down","code":"KeyJ","timestampMs":1000.0,"keyKind":"char","dwellMs":25.0}"#,
    )
    .await;

    let mut got_action = false;
    let mut got_telemetry = false;
    for _ in 0..25 {
        if got_action && got_telemetry {
            break;
        }
        match ws.recv_server_msg().await {
            WsServerMessage::ActionEvent(ev) => {
                if ev.is_note_on {
                    got_action = true;
                }
            }
            WsServerMessage::Telemetry(tel) => {
                if tel.piece_id == "canon_variation" && tel.zero_gate_open {
                    got_telemetry = true;
                }
            }
            _ => {}
        }
    }
    assert!(got_action, "expected ActionEvent after raw_key_event");
    assert!(got_telemetry, "expected Telemetry after raw_key_event");

    // 4. Calibrate personal MARW profile using collected live telemetry frames + rollback
    let mock_gpu = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_gpu.local_addr().unwrap();
    let v1_b64 = BASE64.encode(MarwWeights::neutral(1).to_bytes());
    let v2_b64 = BASE64.encode(MarwWeights::neutral(2).to_bytes());
    let gpu_task = tokio::spawn(async move {
        for (idx, b64) in [(1, v1_b64), (2, v2_b64)] {
            let (mut sock, _) = mock_gpu.accept().await.unwrap();
            drain_http_request(&mut sock).await;
            let body = serde_json::json!({
                "ok": true,
                "backend": "numpy_cpu",
                "trainSec": 0.25,
                "snapshotVersion": idx,
                "marwBase64": b64,
                "metrics": {
                    "finalLoss": 0.02 / idx as f32,
                    "validatorPassed": true
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let mut cfg = server.runtime().config_snapshot();
    cfg.gpu_worker.endpoint = format!("http://{mock_addr}");
    client
        .put(format!("{base}/api/v1/config"))
        .json(&cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    for expected_ver in [1u32, 2u32] {
        let cal_resp = client
            .post(format!("{base}/api/v1/profiles/calibrate"))
            .json(&serde_json::json!({ "profileId": "default", "steps": 10 }))
            .send()
            .await
            .unwrap();
        let status = cal_resp.status();
        let cal_text = cal_resp.text().await.unwrap();
        assert_eq!(status, 200, "calibrate failed: {cal_text}");
        let cal_json: serde_json::Value = serde_json::from_str(&cal_text).unwrap();
        assert_eq!(cal_json["snapshotVersion"], expected_ver);
    }

    let rollback_resp: serde_json::Value = client
        .post(format!("{base}/api/v1/profiles/rollback"))
        .json(&serde_json::json!({ "profileId": "default", "version": 1 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rollback_resp["snapshotVersion"], 1);
    assert_eq!(rollback_resp["snapshot"]["isActive"], true);

    gpu_task.await.unwrap();
    drop(ws);
    server.shutdown().await;
}

#[tokio::test]
async fn llm_branches_projection_song_analysis_cache_and_storyboard_pipeline() {
    let tmp = TempDirGuard::new();
    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, None)
        .await
        .unwrap();
    let base = format!("http://{}", server.addr());
    let client = http_client();

    let mock_llm = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llm_addr = mock_llm.local_addr().unwrap();

    let mut branches_obj = serde_json::Map::new();
    for kind in [
        "sparse",
        "standard",
        "virtuoso",
        "dark_minor",
        "jazz",
        "baroque",
        "vamp_improv",
    ] {
        // Deliberately include out-of-key MIDI 61 (C#4 in D major? Wait: canon_variation is D major,
        // tonic 2 -> C#4=61 IS in D major; MIDI 63 = D#4 is out-of-key!) to verify legal projection!
        branches_obj.insert(
            kind.to_string(),
            serde_json::json!({
                "chordSymbol": "D",
                "harmonyNote": "tonic",
                "leftEvents": [{
                    "beat": 0.0,
                    "notes": [38, 45],
                    "velocities": [62, 64],
                    "durationBeats": 2.0,
                    "arpeggioSpreadMs": 20.0,
                    "pedalDepth": 0.75
                }],
                "rightEvents": [{
                    "beat": 0.0,
                    "notes": [63],
                    "velocities": [78],
                    "durationBeats": 1.0,
                    "articulation": "legato",
                    "ornamentNotes": []
                }],
                "orchestraHints": {
                    "stringsGain": 0.2,
                    "erhuGain": 0.0,
                    "guzhengGain": 0.0,
                    "clarinetGain": 0.0
                }
            }),
        );
    }

    let branches_content = serde_json::json!({ "branches": branches_obj }).to_string();
    let analysis_content = serde_json::json!({
        "overview": "D major canon progression",
        "keyAndHarmony": "I - V - vi - iii - IV - I - IV - V",
        "technicalFocus": ["Balanced left-hand roll"],
        "practiceSteps": ["Hands separate at 68 BPM"],
        "sections": [{
            "name": "Variation I",
            "startMeasure": 0,
            "endMeasure": 7,
            "role": "intro",
            "harmonicSummary": "Pachelbel cycle",
            "rhythmDifficulty": "low",
            "expressionTips": "gentle pulse",
            "targetEnergy": 0.4
        }]
    })
    .to_string();
    let storyboard_content = serde_json::json!({
        "title": "Humming Sketch",
        "styleLabel": "chamber",
        "bpm": 88.0,
        "timeSignature": "4/4",
        "keyTonicPc": 0,
        "isMinor": false,
        "sections": [{
            "name": "Intro",
            "role": "intro",
            "bars": 4,
            "energy": 0.4,
            "branch": "sparse",
            "instruments": ["piano", "strings"],
            "chordProgression": ["C", "G", "Am", "F"],
            "arrangementNote": "Open fifths"
        }]
    })
    .to_string();

    let llm_task = tokio::spawn(async move {
        for content in [branches_content, analysis_content, storyboard_content] {
            let (mut sock, _) = mock_llm.accept().await.unwrap();
            drain_http_request(&mut sock).await;
            let envelope = serde_json::json!({
                "choices": [{ "message": { "role": "assistant", "content": content } }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                envelope.len(),
                envelope
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
            let _ = sock.shutdown().await;
        }
    });

    let mut cfg = server.runtime().config_snapshot();
    cfg.llm.endpoint = format!("http://{llm_addr}/v1");
    cfg.llm.model = "unit-llm".to_string();
    client
        .put(format!("{base}/api/v1/config"))
        .json(&cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // 1. Branches + harmony repair
    let branch_res: unstrung_protocol::BranchGenerationResult = client
        .post(format!("{base}/api/v1/llm/branches"))
        .json(&serde_json::json!({ "pieceId": "canon_variation", "measureIndex": 0 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(branch_res.branches.len(), 7);
    assert!(branch_res.illegal_notes_repaired >= 7);

    // 2. Song analysis + SQLite cache hit (only 1 LLM request used for 2 calls)
    let analysis1: unstrung_protocol::SongAnalysis = client
        .post(format!("{base}/api/v1/repertoire/canon_variation/analysis"))
        .json(&serde_json::json!({ "locale": "en-US", "force": false }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(analysis1.overview, "D major canon progression");

    let analysis_cached: unstrung_protocol::SongAnalysis = client
        .get(format!("{base}/api/v1/repertoire/canon_variation/analysis?locale=en-US"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(analysis_cached, analysis1);

    // 3. Storyboard generation -> persisted ConcertPiece in SQLite
    let sb_res: unstrung_protocol::StoryboardResult = client
        .post(format!("{base}/api/v1/storyboard/generate"))
        .json(&serde_json::json!({
            "transcription": {
                "backend": "dsp_yin",
                "durationSec": 2.0,
                "estimatedBpm": 88.0,
                "keyTonicPc": 0,
                "isMinor": false,
                "notes": [{
                    "startSec": 0.0,
                    "endSec": 0.5,
                    "midi": 64,
                    "velocity": 80,
                    "confidence": 0.95
                }],
                "tempoCurve": [],
                "pitchContour": []
            },
            "prompt": "Warm piano and strings",
            "styleId": null,
            "locale": "en-US",
            "title": "Custom Storyboard Title"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sb_res.piece.title, "Custom Storyboard Title");
    assert_eq!(sb_res.piece.measures.len(), 4);

    let persisted: ConcertPiece = client
        .get(format!("{base}/api/v1/repertoire/{}", sb_res.piece.id))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(persisted.id, sb_res.piece.id);

    llm_task.await.unwrap();
    server.shutdown().await;
}

#[tokio::test]
async fn v41_select_piece_chord_pad_phase_wheel_channel_gains_and_unstrung_act() {
    let tmp = TempDirGuard::new();
    let web_dist = tmp.0.join("web_dist");
    std::fs::create_dir_all(&web_dist).unwrap();
    std::fs::write(
        web_dist.join("index.html"),
        "<!doctype html><html><body>UNSTRUNG TEST</body></html>",
    )
    .unwrap();

    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, Some(web_dist))
        .await
        .unwrap();
    let addr = server.addr();
    let base = format!("http://{addr}");
    let client = http_client();

    // Verify SPA static index serving on the embedded server root
    let root_html = client
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(root_html.contains("UNSTRUNG TEST"));

    let mut ws = TestWsClient::connect(addr).await;

    let initial_piece_id = match ws.recv_server_msg().await {
        WsServerMessage::Hello {
            active_piece_id, ..
        } => active_piece_id.expect("initial piece should be selected"),
        other => panic!("expected Hello, got {other:?}"),
    };
    match ws.recv_server_msg().await {
        WsServerMessage::Status { .. } => {}
        other => panic!("expected Status, got {other:?}"),
    }
    match ws.recv_server_msg().await {
        WsServerMessage::HardwareStatus(_) => {}
        other => panic!("expected HardwareStatus on WS connect, got {other:?}"),
    }

    // 1. SelectPiece immediately emits fresh Telemetry with the new pieceId (no stale race)
    let target_a = if initial_piece_id == "moonlight_sonata" {
        "canon_variation"
    } else {
        "moonlight_sonata"
    };
    ws.send_text(&format!(r#"{{"type":"select_piece","pieceId":"{target_a}"}}"#))
        .await;

    let tel_a = loop {
        match ws.recv_server_msg().await {
            WsServerMessage::Telemetry(tel) => break tel,
            WsServerMessage::Status { .. } | WsServerMessage::HardwareStatus(_) => continue,
            other => panic!("unexpected WS message after SelectPiece {target_a}: {other:?}"),
        }
    };
    assert_eq!(tel_a.piece_id, target_a);

    let target_b = if target_a == "clair_de_lune" {
        "gymnopedie_no1"
    } else {
        "clair_de_lune"
    };
    ws.send_text(&format!(r#"{{"type":"select_piece","pieceId":"{target_b}"}}"#))
        .await;

    let tel_b = loop {
        match ws.recv_server_msg().await {
            WsServerMessage::Telemetry(tel) => break tel,
            WsServerMessage::Status { .. } | WsServerMessage::HardwareStatus(_) => continue,
            other => panic!("unexpected WS message after SelectPiece {target_b}: {other:?}"),
        }
    };
    assert_eq!(tel_b.piece_id, target_b);

    // 2. SetChannelGains updates active channels in Telemetry
    ws.send_text(r#"{"type":"set_channel_gains","gains":{"0":0.9,"5":0.7,"7":0.6,"1":0.0,"2":0.0,"3":0.0,"4":0.0}}"#)
        .await;

    let tel_gains = loop {
        match ws.recv_server_msg().await {
            WsServerMessage::Telemetry(tel)
                if tel.active_instrument_channels.contains(&5)
                    && tel.active_instrument_channels.contains(&7) =>
            {
                break tel;
            }
            _ => continue,
        }
    };
    assert!(tel_gains.active_instrument_channels.contains(&0));
    assert!(tel_gains.active_instrument_channels.contains(&5));
    assert!(tel_gains.active_instrument_channels.contains(&7));

    // 3. Start recording, trigger chord pad + phase wheel + keystroke, verify ActionEvents
    ws.send_text(r#"{"type":"action_record","action":"start"}"#)
        .await;
    ws.send_text(
        r#"{"type":"trigger_chord_pad","rootRelPc":7,"quality":"dom7","velocity":92,"isNoteOn":true}"#,
    )
    .await;

    let mut pad_action = false;
    let mut pad_tel = false;
    for _ in 0..32 {
        if pad_action && pad_tel {
            break;
        }
        match ws.recv_server_msg().await {
            WsServerMessage::ActionEvent(ev) if ev.is_note_on => {
                pad_action = true;
            }
            WsServerMessage::Telemetry(tel)
                if tel.chord_root_rel_pc == 7 && tel.chord_quality == "dom7" =>
            {
                pad_tel = true;
            }
            _ => {}
        }
    }
    assert!(pad_action, "expected ActionEvent from TriggerChordPad");
    assert!(pad_tel, "expected live chord Telemetry from TriggerChordPad");

    tokio::time::sleep(Duration::from_millis(25)).await;
    ws.send_text(
        r#"{"type":"trigger_chord_pad","rootRelPc":7,"quality":"dom7","velocity":0,"isNoteOn":false}"#,
    )
    .await;

    ws.send_text(r#"{"type":"phase_wheel","delta":0.35,"velocity":88}"#)
        .await;
    let mut wheel_action = false;
    for _ in 0..32 {
        match ws.recv_server_msg().await {
            WsServerMessage::ActionEvent(ev) if ev.is_note_on => {
                wheel_action = true;
                break;
            }
            _ => {}
        }
    }
    assert!(wheel_action, "expected ActionEvent from PhaseWheel");

    tokio::time::sleep(Duration::from_millis(25)).await;
    ws.send_text(
        r#"{"type":"raw_key_event","action":"down","code":"KeyJ","timestampMs":1200.0,"keyKind":"char","dwellMs":30.0}"#,
    )
    .await;
    let mut key_action = false;
    for _ in 0..32 {
        match ws.recv_server_msg().await {
            WsServerMessage::ActionEvent(ev) if ev.is_note_on => {
                key_action = true;
                break;
            }
            _ => {}
        }
    }
    assert!(key_action, "expected ActionEvent from RawKeyEvent during recording");
    tokio::time::sleep(Duration::from_millis(25)).await;
    ws.send_text(
        r#"{"type":"raw_key_event","action":"up","code":"KeyJ","timestampMs":1280.0,"keyKind":"char","dwellMs":80.0}"#,
    )
    .await;
    ws.send_text(r#"{"type":"action_record","action":"stop"}"#)
        .await;
    // Sync with Ping -> Pong to guarantee stop processed before GET
    ws.send_text(r#"{"type":"ping"}"#).await;
    loop {
        if matches!(ws.recv_server_msg().await, WsServerMessage::Pong) {
            break;
        }
    }

    // 4. GET /api/v1/recording/unstrung-act returns 4-layer UnstrungActFile with handKeyframes
    let act_resp = client
        .get(format!("{base}/api/v1/recording/unstrung-act"))
        .send()
        .await
        .unwrap();
    assert_eq!(act_resp.status(), 200);
    let act: UnstrungActFile = act_resp.json().await.unwrap();
    assert_eq!(act.piece_id, target_b);
    assert!(
        !act.sound_events.is_empty(),
        "expected soundEvents in UnstrungActFile"
    );
    assert!(
        !act.hand_keyframes.is_empty(),
        "expected biomechanical handKeyframes in UnstrungActFile"
    );
    assert!(
        act.hand_keyframes.iter().any(|kf| !kf.fingers.is_empty()),
        "expected 10-finger assignments inside handKeyframes"
    );

    // 5. POST /api/v1/recording/unstrung-act imports cleanly & rejects invalid bpm
    let mut bad_act = act.clone();
    bad_act.bpm = 0.0;
    let bad_resp = client
        .post(format!("{base}/api/v1/recording/unstrung-act"))
        .json(&bad_act)
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), 400);

    let import_resp = client
        .post(format!("{base}/api/v1/recording/unstrung-act"))
        .json(&act)
        .send()
        .await
        .unwrap();
    assert_eq!(import_resp.status(), 200);
    let imported_act: UnstrungActFile = import_resp.json().await.unwrap();
    assert_eq!(imported_act.piece_id, act.piece_id);
    assert_eq!(imported_act.sound_events.len(), act.sound_events.len());

    // 6. Toggling globalKeyboardCapture via SetConductorConfig handles cleanly without panics
    let cfg_on = unstrung_protocol::ConductorConfig {
        global_keyboard_capture: true,
        ..Default::default()
    };
    let enable_msg = serde_json::json!({
        "type": "set_conductor_config",
        "config": cfg_on,
    })
    .to_string();
    ws.send_text(&enable_msg).await;
    let cfg_off = unstrung_protocol::ConductorConfig {
        global_keyboard_capture: false,
        ..Default::default()
    };
    let disable_msg = serde_json::json!({
        "type": "set_conductor_config",
        "config": cfg_off,
    })
    .to_string();
    ws.send_text(&disable_msg).await;

    ws.send_text(r#"{"type":"ping"}"#).await;
    loop {
        if matches!(ws.recv_server_msg().await, WsServerMessage::Pong) {
            break;
        }
    }

    drop(ws);
    server.shutdown().await;
}

#[tokio::test]
async fn dpo_fails_fast_400_without_two_real_takes_and_succeeds_after_two_completed_takes() {
    let tmp = TempDirGuard::new();
    let server = UnstrungRuntime::spawn_bound(test_loaded_config(&tmp.0), None, None)
        .await
        .unwrap();
    let addr = server.addr();
    let base = format!("http://{addr}");
    let client = http_client();

    let mock_gpu = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_gpu.local_addr().unwrap();
    let captured_dpo_body = std::sync::Arc::new(parking_lot::Mutex::new(String::new()));
    let captured_clone = std::sync::Arc::clone(&captured_dpo_body);
    let dpo_b64 = BASE64.encode(MarwWeights::neutral(4).to_bytes());
    let gpu_task = tokio::spawn(async move {
        let (mut sock, _) = mock_gpu.accept().await.unwrap();
        let mut buf = Vec::new();
        let mut tmp_b = [0u8; 4096];
        let header_end = loop {
            let n = sock.read(&mut tmp_b).await.unwrap();
            if n == 0 {
                break 0;
            }
            buf.extend_from_slice(&tmp_b[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]);
        let content_len = headers
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.trim()
                    .eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = sock.read(&mut tmp_b).await.unwrap();
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp_b[..n]);
        }
        *captured_clone.lock() =
            String::from_utf8_lossy(&buf[header_end..header_end + content_len]).into_owned();

        let body = serde_json::json!({
            "ok": true,
            "backend": "numpy_cpu",
            "updateSec": 0.08,
            "snapshotVersion": 4,
            "marwBase64": dpo_b64,
            "metrics": {
                "finalLoss": 0.015,
                "validatorPassed": true
            }
        })
        .to_string();
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(resp.as_bytes()).await.unwrap();
        let _ = sock.shutdown().await;
    });

    let mut cfg = server.runtime().config_snapshot();
    cfg.gpu_worker.endpoint = format!("http://{mock_addr}");
    client
        .put(format!("{base}/api/v1/config"))
        .json(&cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    // 0 takes -> MUST fail fast with 400 INSUFFICIENT_PREFERENCE_DATA (never fabricate [0; 8])
    let empty_dpo = client
        .post(format!("{base}/api/v1/profiles/dpo"))
        .json(&serde_json::json!({ "profileId": "default" }))
        .send()
        .await
        .unwrap();
    assert_eq!(empty_dpo.status(), 400);
    let err_json: serde_json::Value = empty_dpo.json().await.unwrap();
    assert_eq!(err_json["code"], "INSUFFICIENT_PREFERENCE_DATA");

    let mut ws = TestWsClient::connect(addr).await;
    let _ = ws.recv_server_msg().await; // Hello
    let _ = ws.recv_server_msg().await; // Status
    let _ = ws.recv_server_msg().await; // HardwareStatus

    // Complete Take 1 (press KeyJ -> wait active telemetry -> release KeyJ -> wait closed telemetry)
    ws.send_text(
        r#"{"type":"raw_key_event","action":"down","code":"KeyJ","timestampMs":1000.0,"keyKind":"char","dwellMs":0.0}"#,
    )
    .await;
    loop {
        if let WsServerMessage::Telemetry(t) = ws.recv_server_msg().await
            && t.zero_gate_open
        {
            break;
        }
    }
    ws.send_text(
        r#"{"type":"raw_key_event","action":"up","code":"KeyJ","timestampMs":1080.0,"keyKind":"char","dwellMs":80.0}"#,
    )
    .await;
    loop {
        if let WsServerMessage::Telemetry(t) = ws.recv_server_msg().await
            && !t.zero_gate_open
        {
            break;
        }
    }

    // Only 1 take -> MUST STILL fail fast with 400 INSUFFICIENT_PREFERENCE_DATA
    let one_take_dpo = client
        .post(format!("{base}/api/v1/profiles/dpo"))
        .json(&serde_json::json!({ "profileId": "default" }))
        .send()
        .await
        .unwrap();
    assert_eq!(one_take_dpo.status(), 400);

    // Complete Take 2 (press KeyK -> wait active telemetry -> release KeyK -> wait closed telemetry)
    ws.send_text(
        r#"{"type":"raw_key_event","action":"down","code":"KeyK","timestampMs":1300.0,"keyKind":"char","dwellMs":0.0}"#,
    )
    .await;
    loop {
        if let WsServerMessage::Telemetry(t) = ws.recv_server_msg().await
            && t.zero_gate_open
        {
            break;
        }
    }
    ws.send_text(
        r#"{"type":"raw_key_event","action":"up","code":"KeyK","timestampMs":1390.0,"keyKind":"char","dwellMs":90.0}"#,
    )
    .await;
    loop {
        if let WsServerMessage::Telemetry(t) = ws.recv_server_msg().await
            && !t.zero_gate_open
        {
            break;
        }
    }

    // Now 2 real takes exist -> DPO succeeds using real non-zero preferred & rejected trajectories!
    let ok_dpo = client
        .post(format!("{base}/api/v1/profiles/dpo"))
        .json(&serde_json::json!({ "profileId": "default" }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_dpo.status(), 200);
    gpu_task.await.unwrap();

    let sent_payload: serde_json::Value =
        serde_json::from_str(&captured_dpo_body.lock()).unwrap();
    let pref_out = sent_payload["preferred"]["output"].as_array().unwrap();
    let rej_out = sent_payload["rejected"]["output"].as_array().unwrap();
    assert!(!pref_out.is_empty() && !rej_out.is_empty());
    assert!(
        rej_out[0]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_f64().unwrap_or(0.0).abs() > 0.01),
        "rejected trajectory must be real non-zero recorded take, never fabricated zeros"
    );

    drop(ws);
    server.shutdown().await;
}

#[tokio::test]
async fn config_put_persists_to_save_target_local_config_and_survives_restart() {
    let tmp = TempDirGuard::new();
    let os_cfg = tmp.0.join("os").join("config.toml");
    let repo_dir = tmp.0.join("repo");
    std::fs::create_dir_all(os_cfg.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&repo_dir).unwrap();

    let local_cfg = repo_dir.join("config.local.toml");
    let seed_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire");
    std::fs::write(
        &os_cfg,
        "locale = \"en-US\"\n[llm]\nmodel = \"stale-os-model\"\n",
    )
    .unwrap();
    std::fs::write(
        &local_cfg,
        format!(
            "locale = \"zh-CN\"\n[server]\nbind_addr = \"127.0.0.1:0\"\nosc_bind_addr = \"\"\n[storage]\ndata_dir = \"{}\"\nrepertoire_seed_dir = \"{}\"\nsoundbank_dir = \"{}\"\n[audio]\nreverb_mix = 0.24\n[llm]\nmodel = \"initial-local-model\"\n",
            tmp.0.join("data").display(),
            seed_dir.display(),
            tmp.0.join("sb").display()
        ),
    )
    .unwrap();

    let loaded1 = unstrung_providers::load_config_from(Some(&os_cfg), Some(&repo_dir), |_| None).unwrap();
    assert_eq!(loaded1.save_target_path, Some(local_cfg.clone()));

    let server1 = UnstrungRuntime::spawn_bound(loaded1, Some("127.0.0.1:0"), None)
        .await
        .unwrap();
    let client = http_client();
    let mut cfg = server1.runtime().config_snapshot();
    cfg.audio.reverb_mix = 0.48;
    cfg.llm.model = "persisted-ui-model".to_string();

    let put_resp = client
        .put(format!("http://{}/api/v1/config", server1.addr()))
        .json(&cfg)
        .send()
        .await
        .unwrap();
    assert_eq!(put_resp.status(), 200);
    server1.shutdown().await;

    // Reload from same os_cfg + repo_dir -> UI edits must survive without being overwritten!
    let loaded2 = unstrung_providers::load_config_from(Some(&os_cfg), Some(&repo_dir), |_| None).unwrap();
    assert!((loaded2.config.audio.reverb_mix - 0.48).abs() < 1e-6);
    assert_eq!(loaded2.config.llm.model, "persisted-ui-model");

    let server2 = UnstrungRuntime::spawn_bound(loaded2, Some("127.0.0.1:0"), None)
        .await
        .unwrap();
    let cfg_env: serde_json::Value = client
        .get(format!("http://{}/api/v1/config", server2.addr()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cfg_env["config"]["llm"]["model"], "persisted-ui-model");
    assert!((cfg_env["config"]["audio"]["reverb_mix"].as_f64().unwrap() - 0.48).abs() < 1e-5);
    server2.shutdown().await;
}

#[tokio::test]
async fn hardware_bus_rest_ws_analog_force_mrhw_binary_and_osc_routes() {
    let tmp = TempDirGuard::new();
    let mut loaded = test_loaded_config(&tmp.0);
    loaded.config.server.osc_bind_addr = "127.0.0.1:0".to_string();

    let server = UnstrungRuntime::spawn_bound(loaded, None, None).await.unwrap();
    let addr = server.addr();
    let base = format!("http://{addr}");
    let client = http_client();

    // 1. GET /api/v1/hardware/inputs returns live HardwareInputStatus with bound UDP addr
    let initial_hw: HardwareInputStatus = client
        .get(format!("{base}/api/v1/hardware/inputs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let udp_addr = initial_hw
        .osc_udp_addr
        .clone()
        .expect("osc_bind_addr=127.0.0.1:0 must expose bound UDP addr");
    assert!(!initial_hw.force_touch_ready);
    assert_eq!(initial_hw.binary_packet_count, 0);
    assert_eq!(initial_hw.osc_packet_count, 0);

    // 2. Connect WS and verify Hello -> Status -> HardwareStatus
    let mut ws = TestWsClient::connect(addr).await;
    assert!(matches!(ws.recv_server_msg().await, WsServerMessage::Hello { .. }));
    assert!(matches!(ws.recv_server_msg().await, WsServerMessage::Status { .. }));
    match ws.recv_server_msg().await {
        WsServerMessage::HardwareStatus(hw) => {
            assert_eq!(hw.osc_udp_addr, Some(udp_addr.clone()));
        }
        other => panic!("expected initial HardwareStatus, got {other:?}"),
    }

    // 3. POST /api/v1/hardware/rescan returns 200 and broadcasts HardwareStatus on WS
    let rescanned: HardwareInputStatus = client
        .post(format!("{base}/api/v1/hardware/rescan"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rescanned.osc_udp_addr, Some(udp_addr.clone()));
    let mut got_rescan_bcast = false;
    for _ in 0..10 {
        if let WsServerMessage::HardwareStatus(_) = ws.recv_server_msg().await {
            got_rescan_bcast = true;
            break;
        }
    }
    assert!(got_rescan_bcast, "expected HardwareStatus broadcast on rescan");

    // 4. Send WS analog_force (ForceTouchTrackpad) -> forceTouchReady=true + Telemetry + HardwareStatus
    ws.send_text(
        r#"{"type":"analog_force","source":"force_touch_trackpad","pressure":0.78,"x":0.44,"y":0.1,"contactArea":0.35,"pedal":0.62,"wheelDelta":0.0,"padIndex":13,"timestampMs":1000.0}"#,
    )
    .await;

    let mut got_force_action = false;
    let mut got_force_telem = false;
    let mut got_force_hw = false;
    for _ in 0..32 {
        if got_force_action && got_force_telem && got_force_hw {
            break;
        }
        match ws.recv_server_msg().await {
            WsServerMessage::ActionEvent(ev) if ev.is_note_on => {
                got_force_action = true;
            }
            WsServerMessage::Telemetry(tel) if (tel.sustain_pedal - 0.62).abs() < 0.05 => {
                got_force_telem = true;
            }
            WsServerMessage::HardwareStatus(hw) if hw.force_touch_ready => {
                assert_eq!(hw.active_source, Some(AnalogInputSource::ForceTouchTrackpad));
                assert!((hw.active_pressure - 0.78).abs() < 0.05);
                got_force_hw = true;
            }
            _ => {}
        }
    }
    assert!(got_force_action, "expected NoteOn from WS analog_force pad_index=13");
    assert!(got_force_telem, "expected sustain_pedal telemetry from WS analog_force");
    assert!(got_force_hw, "expected forceTouchReady=true HardwareStatus broadcast");

    // Release pad 13 before testing UDP frames
    ws.send_text(
        r#"{"type":"analog_force","source":"force_touch_trackpad","pressure":0.0,"x":0.0,"pedal":0.0,"padIndex":13,"timestampMs":1060.0}"#,
    )
    .await;

    // 5. Real loopback UDP 122-byte MRHW v1 binary frame -> binaryPacketCount == 1 & conductor chord trigger
    let udp_sock = tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut mrhw_idle = AnalogHardwareFrame {
        seq: 1,
        timestamp_us: 4_000,
        ..Default::default()
    };
    udp_sock
        .send_to(&mrhw_idle.encode_mrhw_v1(), &udp_addr)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(15)).await;

    mrhw_idle.seq = 2;
    mrhw_idle.timestamp_us = 8_000;
    mrhw_idle.hex_forces[15] = 0.85; // V chord (rel_pc = 7)
    mrhw_idle.ribbon_force = 0.72;
    mrhw_idle.ribbon_pos = 0.85;
    udp_sock
        .send_to(&mrhw_idle.encode_mrhw_v1(), &udp_addr)
        .await
        .unwrap();

    let mut got_mrhw_chord = false;
    for _ in 0..40 {
        match ws.recv_server_msg().await {
            WsServerMessage::Telemetry(tel) if tel.chord_root_rel_pc == 7 => {
                got_mrhw_chord = true;
                break;
            }
            _ => {}
        }
    }
    assert!(got_mrhw_chord, "expected MRHW binary hex[15] chord trigger in Telemetry");

    // Release MRHW sensors cleanly
    let mrhw_rel = AnalogHardwareFrame {
        seq: 3,
        timestamp_us: 16_000,
        ..Default::default()
    };
    udp_sock
        .send_to(&mrhw_rel.encode_mrhw_v1(), &udp_addr)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;

    // 6. Real loopback OSC /unstrung/hex & /unstrung/ribbon packets -> oscPacketCount >= 2 & chord rel_pc=0
    let hex_pkt = rosc::encoder::encode(&rosc::OscPacket::Message(rosc::OscMessage {
        addr: "/unstrung/hex".to_string(),
        args: vec![rosc::OscType::Int(14), rosc::OscType::Float(0.88)],
    }))
    .unwrap();
    udp_sock.send_to(&hex_pkt, &udp_addr).await.unwrap();

    let ribbon_pkt = rosc::encoder::encode(&rosc::OscPacket::Message(rosc::OscMessage {
        addr: "/unstrung/ribbon".to_string(),
        args: vec![rosc::OscType::Float(0.92), rosc::OscType::Float(0.75)],
    }))
    .unwrap();
    udp_sock.send_to(&ribbon_pkt, &udp_addr).await.unwrap();

    // Wait briefly until both UDP packets are processed
    let mut final_hw = None;
    for _ in 0..30 {
        let hw: HardwareInputStatus = client
            .get(format!("{base}/api/v1/hardware/inputs"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if hw.binary_packet_count >= 3 && hw.osc_packet_count >= 2 {
            final_hw = Some(hw);
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    let final_hw = final_hw.expect("expected binaryPacketCount >= 3 and oscPacketCount >= 2");
    assert_eq!(final_hw.binary_packet_count, 3);
    assert_eq!(final_hw.osc_packet_count, 2);
    assert!(final_hw.force_touch_ready);

    drop(ws);
    server.shutdown().await;
}

fn create_test_sfz_piano(dir: &Path) -> unstrung_protocol::SoundBankEntry {
    use std::f32::consts::PI;

    let samples_dir = dir.join("samples");
    std::fs::create_dir_all(&samples_dir).unwrap();
    let wav_path = samples_dir.join("PianoA4.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
    for n in 0..(48_000 / 2) {
        let t = n as f32 / 48_000.0;
        let sample = (2.0 * PI * 440.0 * t).sin() * 0.75;
        writer.write_sample((sample * 32767.0).round() as i16).unwrap();
    }
    writer.finalize().unwrap();

    let sfz_path = dir.join("test_piano.sfz");
    std::fs::write(
        &sfz_path,
        "<control>\ndefault_path=samples/\n<global>\nampeg_attack=0.002\nampeg_release=0.25\n<region>\nsample=PianoA4.wav\nlokey=21\nhikey=108\npitch_keycenter=69\n",
    )
    .unwrap();

    unstrung_protocol::SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Test SFZ Piano".to_string(),
        category: unstrung_protocol::InstrumentCategory::Keyboard,
        format: unstrung_protocol::SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 0,
    }
}

#[tokio::test]
async fn offline_audio_export_routes_render_real_wav_and_m4a_and_handle_empty_recording() {
    let tmp = TempDirGuard::new();
    let mut loaded = test_loaded_config(&tmp.0);
    let sb_dir = tmp.0.join("soundbanks");
    loaded.config.soundbanks = vec![create_test_sfz_piano(&sb_dir)];

    let server = UnstrungRuntime::spawn_bound(loaded, None, None).await.unwrap();
    let base = format!("http://{}", server.addr());
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(60))
        .build()
        .unwrap();

    // 1. Empty recording -> 400 NO_RECORDING_EVENTS
    let empty_rec_resp = client
        .get(format!("{base}/api/v1/recording/export-audio"))
        .send()
        .await
        .unwrap();
    assert_eq!(empty_rec_resp.status(), 400);
    let empty_err: serde_json::Value = empty_rec_resp.json().await.unwrap();
    assert_eq!(empty_err["code"], "NO_RECORDING_EVENTS");

    // 2. Import recording and export WAV + M4A
    let seq = ActionSequence {
        schema_version: 4,
        piece_id: "canon_variation".to_string(),
        title: "Studio Recording Demo".to_string(),
        bpm: 88.0,
        duration_ms: 800.0,
        events: vec![
            ActionEvent {
                timestamp_ms: 0.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 69,
                velocity: 96,
                is_note_on: true,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
            ActionEvent {
                timestamp_ms: 450.0,
                hand: HandRole::Right,
                channel: 0,
                midi: 69,
                velocity: 0,
                is_note_on: false,
                measure_index: 0,
                branch: BranchKind::Standard,
            },
        ],
        controls: vec![ControlFrame {
            timestamp_ms: 0.0,
            channel: 0,
            cc: 64,
            value: 0.85,
        }],
    };
    client
        .post(format!("{base}/api/v1/recording/import"))
        .json(&seq)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();

    let rec_wav_resp = client
        .get(format!("{base}/api/v1/recording/export-audio?format=wav"))
        .send()
        .await
        .unwrap();
    assert_eq!(rec_wav_resp.status(), 200);
    assert_eq!(
        rec_wav_resp.headers().get("content-type").unwrap(),
        "audio/wav"
    );
    let rec_wav = rec_wav_resp.bytes().await.unwrap();
    assert_eq!(&rec_wav[0..4], b"RIFF");
    let mut reader = hound::WavReader::new(std::io::Cursor::new(&rec_wav)).unwrap();
    assert_eq!(reader.spec().sample_rate, 48_000);
    assert_eq!(reader.spec().channels, 2);
    let rec_peak = reader
        .samples::<i16>()
        .map(|s| s.unwrap().unsigned_abs())
        .max()
        .unwrap_or(0);
    assert!(rec_peak > 4_000, "expected audible recording WAV, got peak={rec_peak}");

    let rec_m4a_resp = client
        .get(format!("{base}/api/v1/recording/export-audio?format=m4a"))
        .send()
        .await
        .unwrap();
    assert_eq!(rec_m4a_resp.status(), 200);
    if Path::new("/usr/bin/afconvert").is_file() {
        assert_eq!(
            rec_m4a_resp.headers().get("content-type").unwrap(),
            "audio/mp4"
        );
        let m4a_bytes = rec_m4a_resp.bytes().await.unwrap();
        assert_eq!(&m4a_bytes[4..8], b"ftyp");
    }

    // 3. Repertoire piece export (built-in ConcertPiece -> WAV & M4A)
    let rep_wav_resp = client
        .get(format!("{base}/api/v1/repertoire/canon_variation/export-audio?format=wav"))
        .send()
        .await
        .unwrap();
    assert_eq!(rep_wav_resp.status(), 200);
    assert_eq!(
        rep_wav_resp.headers().get("content-type").unwrap(),
        "audio/wav"
    );
    let rep_wav = rep_wav_resp.bytes().await.unwrap();
    let mut rep_reader = hound::WavReader::new(std::io::Cursor::new(&rep_wav)).unwrap();
    assert_eq!(rep_reader.spec().sample_rate, 48_000);
    assert_eq!(rep_reader.spec().channels, 2);
    let rep_peak = rep_reader
        .samples::<i16>()
        .map(|s| s.unwrap().unsigned_abs())
        .max()
        .unwrap_or(0);
    assert!(rep_peak > 4_000, "expected audible repertoire WAV, got peak={rep_peak}");

    // Unknown piece -> 404
    let missing_resp = client
        .get(format!("{base}/api/v1/repertoire/nonexistent_piece_999/export-audio"))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), 404);

    // Invalid format -> 400
    let bad_fmt_resp = client
        .get(format!("{base}/api/v1/repertoire/canon_variation/export-audio?format=flac"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_fmt_resp.status(), 400);

    server.shutdown().await;
}

#[tokio::test]
async fn config_put_syncs_both_local_and_existing_os_config_for_custom_endpoint() {
    let tmp = TempDirGuard::new();
    let os_cfg = tmp.0.join("os").join("config.toml");
    let repo_dir = tmp.0.join("repo");
    std::fs::create_dir_all(os_cfg.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&repo_dir).unwrap();

    let local_cfg = repo_dir.join("config.local.toml");
    let seed_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire");
    std::fs::write(&os_cfg, "locale = \"zh-CN\"\n[llm]\nmodel = \"old-os\"\n").unwrap();
    std::fs::write(
        &local_cfg,
        format!(
            "locale = \"zh-CN\"\n[server]\nbind_addr = \"127.0.0.1:0\"\nosc_bind_addr = \"\"\n[storage]\ndata_dir = \"{}\"\nrepertoire_seed_dir = \"{}\"\nsoundbank_dir = \"{}\"\n[llm]\nendpoint = \"http://127.0.0.1:8000/v1\"\nmodel = \"old-local\"\n",
            tmp.0.join("data").display(),
            seed_dir.display(),
            tmp.0.join("sb").display()
        ),
    )
    .unwrap();

    let loaded = unstrung_providers::load_config_from(Some(&os_cfg), Some(&repo_dir), |_| None).unwrap();
    let server = UnstrungRuntime::spawn_bound(loaded, Some("127.0.0.1:0"), None)
        .await
        .unwrap();
    let client = http_client();
    let mut cfg = server.runtime().config_snapshot();
    cfg.llm.endpoint = "http://127.0.0.1:11434/v1".to_string();
    cfg.llm.model = "local/qwen-model".to_string();

    client
        .put(format!("http://{}/api/v1/config", server.addr()))
        .json(&cfg)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    server.shutdown().await;

    // Reload with repo_dir (config.local.toml) AND without repo_dir (os_cfg fallback): both stick!
    let reloaded_local = unstrung_providers::load_config_from(Some(&os_cfg), Some(&repo_dir), |_| None).unwrap();
    assert_eq!(reloaded_local.config.llm.endpoint, "http://127.0.0.1:11434/v1");
    assert_eq!(reloaded_local.config.llm.model, "local/qwen-model");

    let reloaded_os_only = unstrung_providers::load_config_from(Some(&os_cfg), None, |_| None).unwrap();
    assert_eq!(reloaded_os_only.config.llm.endpoint, "http://127.0.0.1:11434/v1");
    assert_eq!(reloaded_os_only.config.llm.model, "local/qwen-model");
}
