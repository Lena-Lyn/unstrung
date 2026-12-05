use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::error::AudioError;

pub const MAX_POLYPHONY_VOICES: usize = 96;
const LOOP_CROSSFADE_FRAMES: usize = 1024;

/// Backing storage for decoded or memory-mapped 16-bit PCM sample banks.
pub(crate) enum SampleBacking {
    /// Zero-copy memory-mapped PCM bytes (used for uncompressed LPCM CAF banks).
    MmapI16 {
        _file: File,
        mmap: Mmap,
        data_offset: usize,
        channels: u16,
        is_little_endian: bool,
        total_frames: usize,
        mlocked: bool,
    },
    /// Contiguous heap-allocated 16-bit interleaved PCM buffer (WAV/FLAC/decoded CAF).
    OwnedI16 {
        samples: Box<[i16]>,
        channels: u16,
        total_frames: usize,
        mlocked: bool,
    },
}

impl SampleBacking {
    pub fn from_owned_i16(samples: Vec<i16>, channels: u16, mlock_requested: bool) -> Self {
        let ch = channels.max(1);
        let total_frames = samples.len() / ch as usize;
        let boxed = samples.into_boxed_slice();
        let byte_len = std::mem::size_of_val(&*boxed);
        let mlocked = if mlock_requested && byte_len > 0 {
            pre_read_and_mlock(boxed.as_ptr() as *const u8, byte_len)
        } else {
            false
        };
        Self::OwnedI16 {
            samples: boxed,
            channels: ch,
            total_frames,
            mlocked,
        }
    }

    pub fn from_mmap_lpcm(
        file: File,
        path: &Path,
        data_offset: usize,
        data_bytes: usize,
        channels: u16,
        is_little_endian: bool,
        mlock_requested: bool,
    ) -> Result<Self, AudioError> {
        // SAFETY: The file handle is opened read-only and stays owned for the lifetime of Mmap.
        let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|e| {
            AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: "CAF".to_string(),
                reason: format!("mmap failed: {e}"),
                action_hint: None,
            }
        })?;

        let end = data_offset.saturating_add(data_bytes);
        if end > mmap.len() || channels == 0 {
            return Err(AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: "CAF".to_string(),
                reason: format!(
                    "invalid CAF data region offset={data_offset} len={data_bytes} file_len={}",
                    mmap.len()
                ),
                action_hint: None,
            });
        }

        let frame_bytes = channels as usize * 2;
        let total_frames = data_bytes / frame_bytes;
        if total_frames == 0 {
            return Err(AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: "CAF".to_string(),
                reason: "CAF audio data chunk contains 0 frames".to_string(),
                action_hint: None,
            });
        }

        #[cfg(unix)]
        if !mmap.is_empty() {
            // Hint kernel to page in sample data asynchronously.
            unsafe {
                libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_WILLNEED,
                );
            }
        }

        let mlocked = if mlock_requested && !mmap.is_empty() {
            pre_read_and_mlock(mmap.as_ptr(), mmap.len())
        } else {
            false
        };

        Ok(Self::MmapI16 {
            _file: file,
            mmap,
            data_offset,
            channels,
            is_little_endian,
            total_frames,
            mlocked,
        })
    }

    pub fn total_frames(&self) -> usize {
        match self {
            Self::MmapI16 { total_frames, .. } | Self::OwnedI16 { total_frames, .. } => *total_frames,
        }
    }

    pub fn memory_bytes(&self) -> u64 {
        match self {
            Self::MmapI16 { mmap, .. } => mmap.len() as u64,
            Self::OwnedI16 { samples, .. } => std::mem::size_of_val(&**samples) as u64,
        }
    }

    pub fn is_mlocked(&self) -> bool {
        match self {
            Self::MmapI16 { mlocked, .. } | Self::OwnedI16 { mlocked, .. } => *mlocked,
        }
    }

    #[inline(always)]
    pub fn read_stereo_frame(&self, frame_index: usize) -> (f32, f32) {
        const SCALE: f32 = 1.0 / 32768.0;
        match self {
            Self::OwnedI16 {
                samples,
                channels,
                total_frames,
                ..
            } => {
                if *total_frames == 0 {
                    return (0.0, 0.0);
                }
                let idx = frame_index.min(*total_frames - 1);
                if *channels == 1 {
                    let v = samples[idx] as f32 * SCALE;
                    return (v, v);
                }
                let base = idx * (*channels as usize);
                let l = samples[base] as f32 * SCALE;
                let r = samples[base + 1] as f32 * SCALE;
                (l, r)
            }
            Self::MmapI16 {
                mmap,
                data_offset,
                channels,
                is_little_endian,
                total_frames,
                ..
            } => {
                if *total_frames == 0 {
                    return (0.0, 0.0);
                }
                let idx = frame_index.min(*total_frames - 1);
                let bytes = &mmap[*data_offset..];
                if *channels == 1 {
                    let b = idx * 2;
                    let raw = if *is_little_endian {
                        i16::from_le_bytes([bytes[b], bytes[b + 1]])
                    } else {
                        i16::from_be_bytes([bytes[b], bytes[b + 1]])
                    };
                    let v = raw as f32 * SCALE;
                    return (v, v);
                }
                let b = idx * (*channels as usize) * 2;
                let (l_raw, r_raw) = if *is_little_endian {
                    (
                        i16::from_le_bytes([bytes[b], bytes[b + 1]]),
                        i16::from_le_bytes([bytes[b + 2], bytes[b + 3]]),
                    )
                } else {
                    (
                        i16::from_be_bytes([bytes[b], bytes[b + 1]]),
                        i16::from_be_bytes([bytes[b + 2], bytes[b + 3]]),
                    )
                };
                (l_raw as f32 * SCALE, r_raw as f32 * SCALE)
            }
        }
    }
}

impl Drop for SampleBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        match self {
            Self::MmapI16 { mmap, mlocked, .. } if *mlocked && !mmap.is_empty() => unsafe {
                libc::munlock(mmap.as_ptr() as *const libc::c_void, mmap.len());
            },
            Self::OwnedI16 {
                samples, mlocked, ..
            } if *mlocked && !samples.is_empty() => unsafe {
                libc::munlock(
                    samples.as_ptr() as *const libc::c_void,
                    std::mem::size_of_val(&**samples),
                );
            },
            _ => {}
        }
    }
}

#[cfg(unix)]
fn pre_read_and_mlock(ptr: *const u8, byte_len: usize) -> bool {
    if byte_len == 0 || ptr.is_null() {
        return false;
    }
    // Touch one byte per OS memory page so pages are faulted in before mlock.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let mut offset = 0usize;
    while offset < byte_len {
        // SAFETY: offset < byte_len within allocated/mapped slice.
        let _ = unsafe { std::ptr::read_volatile(ptr.add(offset)) };
        offset += page_size;
    }
    unsafe { libc::mlock(ptr as *const libc::c_void, byte_len) == 0 }
}

#[cfg(not(unix))]
fn pre_read_and_mlock(_ptr: *const u8, _byte_len: usize) -> bool {
    false
}

/// Decoded PCM payload returned by `decode_audio_file`.
pub(crate) struct DecodedPcm {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples_i16: Vec<i16>,
}

/// Decodes WAV/FLAC/AIFF/PCM audio files into interleaved `i16` samples.
pub(crate) fn decode_audio_file(path: &Path, format_label: &str) -> Result<DecodedPcm, AudioError> {
    if !path.exists() {
        return Err(AudioError::SoundBankMissing {
            path: path.display().to_string(),
            reason: "sample file does not exist".to_string(),
            action_hint: Some("Verify all sample assets referenced by the soundbank are present.".to_string()),
        });
    }

    let header = read_header_12(path);
    let is_aiff = header.len() >= 12
        && &header[0..4] == b"FORM"
        && (&header[8..12] == b"AIFF" || &header[8..12] == b"AIFC");

    if is_aiff
        && let Ok(decoded) = decode_aiff_pcm(path)
        && !decoded.samples_i16.is_empty()
    {
        return Ok(decoded);
    }

    match decode_with_symphonia(path, &header) {
        Ok(decoded) if !decoded.samples_i16.is_empty() => Ok(decoded),
        symphonia_res => {
            // Try `hound` for any uncompressed WAV edge cases (e.g. IEEE float or non-standard chunk layout).
            if let Ok(decoded) = decode_wav_with_hound(path)
                && !decoded.samples_i16.is_empty()
            {
                return Ok(decoded);
            }

            // On macOS, fall back to AudioToolbox ExtAudioFile for compressed AIFC/CAF/M4A formats.
            #[cfg(target_os = "macos")]
            if let Ok((samples_i16, channels, sr)) = decode_audio_with_audiotoolbox(path, 44_100.0)
                && !samples_i16.is_empty()
            {
                return Ok(DecodedPcm {
                    sample_rate: sr.round().max(8_000.0) as u32,
                    channels,
                    samples_i16,
                });
            }

            let reason = match symphonia_res {
                Ok(_) => "decoded audio contained 0 sample frames".to_string(),
                Err(e) => e,
            };
            Err(AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: format_label.to_string(),
                reason,
                action_hint: None,
            })
        }
    }
}

fn read_header_12(path: &Path) -> [u8; 12] {
    let mut buf = [0u8; 12];
    if let Ok(mut f) = File::open(path) {
        let _ = f.read(&mut buf);
    }
    buf
}

fn decode_with_symphonia(path: &Path, header: &[u8; 12]) -> Result<DecodedPcm, String> {
    let file = File::open(path).map_err(|e| format!("failed to open sample file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    } else if &header[0..4] == b"RIFF" && &header[8..12] == b"WAVE" {
        hint.with_extension("wav");
    } else if &header[0..4] == b"fLaC" {
        hint.with_extension("flac");
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("symphonia format probe failed: {e}"))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "no playable audio track found".to_string())?;
    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.unwrap_or(44_100);
    let channels = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1)
        .clamp(1, 2);

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("unsupported audio codec: {e}"))?;

    let mut out = Vec::new();
    let mut sample_buf: Option<SampleBuffer<i16>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(format!("packet read error: {e}")),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(audio_buf) => {
                let spec = *audio_buf.spec();
                let ch = spec.channels.count();
                let capacity = audio_buf.capacity() as u64;
                let sbuf = sample_buf.get_or_insert_with(|| SampleBuffer::new(capacity, spec));
                if sbuf.capacity() < audio_buf.frames() * ch {
                    *sbuf = SampleBuffer::new(capacity, spec);
                }
                sbuf.copy_interleaved_ref(audio_buf);
                let decoded_slice = sbuf.samples();
                if ch == channels as usize {
                    out.extend_from_slice(decoded_slice);
                } else if ch > 2 && channels == 2 {
                    for frame in decoded_slice.chunks_exact(ch) {
                        out.push(frame[0]);
                        out.push(frame[1]);
                    }
                } else {
                    for frame in decoded_slice.chunks_exact(ch) {
                        out.push(frame[0]);
                        if channels == 2 {
                            out.push(*frame.get(1).unwrap_or(&frame[0]));
                        }
                    }
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(format!("audio decode failed: {e}")),
        }
    }

    Ok(DecodedPcm {
        sample_rate,
        channels,
        samples_i16: out,
    })
}

fn decode_wav_with_hound(path: &Path) -> Result<DecodedPcm, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("hound WAV open failed: {e}"))?;
    let spec = reader.spec();
    let channels = spec.channels.clamp(1, 2);
    let src_ch = spec.channels as usize;
    let mut raw_samples = Vec::new();

    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let f = s.map_err(|e| format!("WAV float sample error: {e}"))?;
                let scaled = (f.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                raw_samples.push(scaled);
            }
        }
        hound::SampleFormat::Int => {
            let shift = spec.bits_per_sample.saturating_sub(16);
            if spec.bits_per_sample <= 16 {
                let up_shift = 16u16.saturating_sub(spec.bits_per_sample);
                for s in reader.samples::<i16>() {
                    let v = s.map_err(|e| format!("WAV i16 sample error: {e}"))?;
                    raw_samples.push(v << up_shift);
                }
            } else {
                for s in reader.samples::<i32>() {
                    let v = s.map_err(|e| format!("WAV i32 sample error: {e}"))?;
                    raw_samples.push((v >> shift).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
                }
            }
        }
    }

    if src_ch == channels as usize {
        return Ok(DecodedPcm {
            sample_rate: spec.sample_rate,
            channels,
            samples_i16: raw_samples,
        });
    }

    let mut downmixed = Vec::with_capacity((raw_samples.len() / src_ch.max(1)) * channels as usize);
    for frame in raw_samples.chunks_exact(src_ch.max(1)) {
        downmixed.push(frame[0]);
        if channels == 2 {
            downmixed.push(*frame.get(1).unwrap_or(&frame[0]));
        }
    }

    Ok(DecodedPcm {
        sample_rate: spec.sample_rate,
        channels,
        samples_i16: downmixed,
    })
}

fn decode_aiff_pcm(path: &Path) -> Result<DecodedPcm, String> {
    let raw = std::fs::read(path).map_err(|e| format!("failed to open AIFF file: {e}"))?;
    if raw.len() < 12 || &raw[0..4] != b"FORM" {
        return Err("missing FORM AIFF header".to_string());
    }
    let form_type = &raw[8..12];
    if form_type != b"AIFF" && form_type != b"AIFC" {
        return Err("not an AIFF or AIFC container".to_string());
    }
    let is_aifc = form_type == b"AIFC";

    let mut channels = 0u16;
    let mut num_frames = 0usize;
    let mut sample_size = 0u16;
    let mut sample_rate = 44_100u32;
    let mut compression = *b"NONE";
    let mut ssnd_slice: Option<&[u8]> = None;

    let mut cursor = 12usize;
    while cursor + 8 <= raw.len() {
        let fourcc = &raw[cursor..cursor + 4];
        let chunk_size = u32::from_be_bytes(raw[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let body_start = cursor + 8;
        let body_end = body_start.saturating_add(chunk_size).min(raw.len());
        let body = &raw[body_start..body_end];

        if fourcc == b"COMM" && body.len() >= 18 {
            let ch = i16::from_be_bytes(body[0..2].try_into().unwrap());
            if ch <= 0 {
                return Err(format!("invalid AIFF channel count {ch}"));
            }
            channels = ch as u16;
            num_frames = u32::from_be_bytes(body[2..6].try_into().unwrap()) as usize;
            sample_size = i16::from_be_bytes(body[6..8].try_into().unwrap()).max(0) as u16;
            let sr_f64 = decode_ieee754_extended_80(&body[8..18]);
            if sr_f64.is_finite() && (8_000.0..=384_000.0).contains(&sr_f64) {
                sample_rate = sr_f64.round() as u32;
            }
            if is_aifc && body.len() >= 22 {
                compression.copy_from_slice(&body[18..22]);
            }
        } else if fourcc == b"SSND" && body.len() >= 8 {
            let ssnd_offset = u32::from_be_bytes(body[0..4].try_into().unwrap()) as usize;
            let pcm_start = 8usize.saturating_add(ssnd_offset).min(body.len());
            ssnd_slice = Some(&body[pcm_start..]);
        }

        let padded_size = chunk_size + (chunk_size & 1);
        let next = body_start.saturating_add(padded_size);
        if next <= cursor {
            break;
        }
        cursor = next;
    }

    let Some(pcm_bytes) = ssnd_slice else {
        return Err("AIFF missing SSND audio data chunk".to_string());
    };
    if channels == 0 || sample_size == 0 {
        return Err("AIFF missing valid COMM chunk".to_string());
    }

    let little_endian = &compression == b"sowt";
    let is_float = &compression == b"fl32";
    let is_pcm_codec = &compression == b"NONE"
        || &compression == b"twos"
        || &compression == b"sowt"
        || &compression == b"fl32";
    if !is_pcm_codec {
        return Err(format!(
            "unsupported AIFC compression '{}'",
            String::from_utf8_lossy(&compression)
        ));
    }

    let bytes_per_sample = ((sample_size as usize).div_ceil(8)).max(1);
    let bytes_per_frame = bytes_per_sample * channels as usize;
    let available_frames = pcm_bytes.len() / bytes_per_frame;
    let frame_count = if num_frames > 0 {
        num_frames.min(available_frames)
    } else {
        available_frames
    };
    if frame_count == 0 {
        return Err("AIFF SSND chunk contains 0 sample frames".to_string());
    }

    let out_channels = channels.clamp(1, 2);
    let src_ch = channels as usize;
    let mut out = Vec::with_capacity(frame_count * out_channels as usize);

    for f in 0..frame_count {
        let frame_base = f * bytes_per_frame;
        for c in 0..(out_channels as usize) {
            let ch_idx = c.min(src_ch - 1);
            let s_off = frame_base + ch_idx * bytes_per_sample;
            let s_slice = &pcm_bytes[s_off..s_off + bytes_per_sample];
            let sample_i16 = if is_float && bytes_per_sample == 4 {
                let val = if little_endian {
                    f32::from_le_bytes(s_slice.try_into().unwrap())
                } else {
                    f32::from_be_bytes(s_slice.try_into().unwrap())
                };
                (val.clamp(-1.0, 1.0) * 32767.0).round() as i16
            } else {
                match bytes_per_sample {
                    1 => (s_slice[0] as i8 as i16) << 8,
                    2 => {
                        if little_endian {
                            i16::from_le_bytes([s_slice[0], s_slice[1]])
                        } else {
                            i16::from_be_bytes([s_slice[0], s_slice[1]])
                        }
                    }
                    3 => {
                        let i24 = if little_endian {
                            ((s_slice[2] as i8 as i32) << 16)
                                | ((s_slice[1] as i32) << 8)
                                | (s_slice[0] as i32)
                        } else {
                            ((s_slice[0] as i8 as i32) << 16)
                                | ((s_slice[1] as i32) << 8)
                                | (s_slice[2] as i32)
                        };
                        (i24 >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16
                    }
                    4 => {
                        let v32 = if little_endian {
                            i32::from_le_bytes(s_slice.try_into().unwrap())
                        } else {
                            i32::from_be_bytes(s_slice.try_into().unwrap())
                        };
                        (v32 >> 16) as i16
                    }
                    _ => return Err(format!("unsupported AIFF bit depth {sample_size}")),
                }
            };
            out.push(sample_i16);
        }
    }

    Ok(DecodedPcm {
        sample_rate,
        channels: out_channels,
        samples_i16: out,
    })
}

fn decode_ieee754_extended_80(bytes: &[u8]) -> f64 {
    if bytes.len() < 10 {
        return 0.0;
    }
    let sign = if (bytes[0] & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (((bytes[0] & 0x7F) as i32) << 8) | (bytes[1] as i32);
    let mantissa = u64::from_be_bytes(bytes[2..10].try_into().unwrap());
    if exp == 0 && mantissa == 0 {
        return 0.0;
    }
    if exp == 0x7FFF {
        return 0.0;
    }
    sign * (mantissa as f64) * 2.0_f64.powi(exp - 16_383 - 63)
}

#[cfg(target_os = "macos")]
pub(crate) fn decode_audio_with_audiotoolbox(
    path: &Path,
    fallback_sr: f64,
) -> Result<(Vec<i16>, u16, f64), String> {
    use std::ffi::c_void;
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct AudioStreamBasicDescription {
        m_sample_rate: f64,
        m_format_id: u32,
        m_format_flags: u32,
        m_bytes_per_packet: u32,
        m_frames_per_packet: u32,
        m_bytes_per_frame: u32,
        m_channels_per_frame: u32,
        m_bits_per_channel: u32,
        m_reserved: u32,
    }

    #[repr(C)]
    struct AudioBuffer {
        m_number_channels: u32,
        m_data_byte_size: u32,
        m_data: *mut c_void,
    }

    #[repr(C)]
    struct AudioBufferList {
        m_number_buffers: u32,
        m_buffers: [AudioBuffer; 1],
    }

    type OSStatus = i32;
    type ExtAudioFileRef = *mut c_void;
    type CFURLRef = *const c_void;
    type CFAllocatorRef = *const c_void;

    const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
    const K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER: u32 = 1 << 2;
    const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
    const K_EXT_PROP_FILE_DATA_FORMAT: u32 = u32::from_be_bytes(*b"ffmt");
    const K_EXT_PROP_CLIENT_DATA_FORMAT: u32 = u32::from_be_bytes(*b"cfmt");
    const K_EXT_PROP_FILE_LENGTH_FRAMES: u32 = u32::from_be_bytes(*b"#frm");

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFURLCreateFromFileSystemRepresentation(
            allocator: CFAllocatorRef,
            buffer: *const u8,
            buf_len: isize,
            is_directory: u8,
        ) -> CFURLRef;
        fn CFRelease(cf: *const c_void);
    }

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn ExtAudioFileOpenURL(
            in_file_url: CFURLRef,
            out_ext_audio_file: *mut ExtAudioFileRef,
        ) -> OSStatus;
        fn ExtAudioFileDispose(in_ext_audio_file: ExtAudioFileRef) -> OSStatus;
        fn ExtAudioFileGetProperty(
            in_ext_audio_file: ExtAudioFileRef,
            in_property_id: u32,
            io_property_data_size: *mut u32,
            out_property_data: *mut c_void,
        ) -> OSStatus;
        fn ExtAudioFileSetProperty(
            in_ext_audio_file: ExtAudioFileRef,
            in_property_id: u32,
            in_property_data_size: u32,
            in_property_data: *const c_void,
        ) -> OSStatus;
        fn ExtAudioFileRead(
            in_ext_audio_file: ExtAudioFileRef,
            io_number_frames: *mut u32,
            io_data: *mut AudioBufferList,
        ) -> OSStatus;
    }

    let path_bytes = path.as_os_str().as_bytes();
    unsafe {
        let cf_url = CFURLCreateFromFileSystemRepresentation(
            std::ptr::null(),
            path_bytes.as_ptr(),
            path_bytes.len() as isize,
            0,
        );
        if cf_url.is_null() {
            return Err("failed to create CFURL for audio file".to_string());
        }

        let mut ext_file: ExtAudioFileRef = std::ptr::null_mut();
        let st = ExtAudioFileOpenURL(cf_url, &mut ext_file);
        CFRelease(cf_url);
        if st != 0 || ext_file.is_null() {
            return Err(format!("ExtAudioFileOpenURL failed with OSStatus {st}"));
        }

        struct DisposeGuard(ExtAudioFileRef);
        impl Drop for DisposeGuard {
            fn drop(&mut self) {
                unsafe {
                    ExtAudioFileDispose(self.0);
                }
            }
        }
        let _guard = DisposeGuard(ext_file);

        let mut src_asbd = AudioStreamBasicDescription::default();
        let mut asbd_size = std::mem::size_of::<AudioStreamBasicDescription>() as u32;
        let st = ExtAudioFileGetProperty(
            ext_file,
            K_EXT_PROP_FILE_DATA_FORMAT,
            &mut asbd_size,
            (&mut src_asbd as *mut AudioStreamBasicDescription).cast(),
        );
        if st != 0 || !(1..=2).contains(&src_asbd.m_channels_per_frame) {
            return Err(format!(
                "unsupported AudioToolbox stream format (status={st}, ch={})",
                src_asbd.m_channels_per_frame
            ));
        }

        let mut total_frames_hdr: i64 = 0;
        let mut len_size = std::mem::size_of::<i64>() as u32;
        let _ = ExtAudioFileGetProperty(
            ext_file,
            K_EXT_PROP_FILE_LENGTH_FRAMES,
            &mut len_size,
            (&mut total_frames_hdr as *mut i64).cast(),
        );

        let ch = src_asbd.m_channels_per_frame as u16;
        let target_sr = if src_asbd.m_sample_rate > 0.0 {
            src_asbd.m_sample_rate
        } else {
            fallback_sr
        };

        let client_asbd = AudioStreamBasicDescription {
            m_sample_rate: target_sr,
            m_format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            m_format_flags: K_AUDIO_FORMAT_FLAG_IS_SIGNED_INTEGER | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            m_bytes_per_packet: 2 * ch as u32,
            m_frames_per_packet: 1,
            m_bytes_per_frame: 2 * ch as u32,
            m_channels_per_frame: ch as u32,
            m_bits_per_channel: 16,
            m_reserved: 0,
        };

        let st = ExtAudioFileSetProperty(
            ext_file,
            K_EXT_PROP_CLIENT_DATA_FORMAT,
            std::mem::size_of::<AudioStreamBasicDescription>() as u32,
            (&client_asbd as *const AudioStreamBasicDescription).cast(),
        );
        if st != 0 {
            return Err(format!("ExtAudioFileSetProperty failed with OSStatus {st}"));
        }

        let est_frames = (total_frames_hdr.max(0) as usize).saturating_add(4096);
        let mut out = Vec::with_capacity(est_frames * ch as usize);
        const CHUNK_FRAMES: usize = 32768;
        let mut chunk_buf = vec![0i16; CHUNK_FRAMES * ch as usize];

        loop {
            let mut io_frames = CHUNK_FRAMES as u32;
            let mut abl = AudioBufferList {
                m_number_buffers: 1,
                m_buffers: [AudioBuffer {
                    m_number_channels: ch as u32,
                    m_data_byte_size: (CHUNK_FRAMES * client_asbd.m_bytes_per_frame as usize)
                        as u32,
                    m_data: chunk_buf.as_mut_ptr().cast(),
                }],
            };

            let read_st = ExtAudioFileRead(ext_file, &mut io_frames, &mut abl);
            if read_st != 0 {
                return Err(format!("ExtAudioFileRead failed with OSStatus {read_st}"));
            }
            if io_frames == 0 {
                break;
            }
            out.extend_from_slice(&chunk_buf[..io_frames as usize * ch as usize]);
        }

        if out.is_empty() {
            return Err("AudioToolbox decoded 0 frames".to_string());
        }

        Ok((out, ch, target_sr))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SamplerProfile {
    ConcertGrand,
    Erhu,
    Guzheng,
    Standard,
}

#[derive(Debug, Clone)]
pub(crate) struct SamplerZone {
    pub sample_bank_index: usize,
    pub sample_rate: f64,
    pub root_key: i32,
    pub key_low: u8,
    pub key_high: u8,
    pub vel_low: u8,
    pub vel_high: u8,
    pub fine_tune_cents: i32,
    pub coarse_tune_semitones: i32,
    pub pitch_keytrack: f32,
    pub pan: f32, // -1.0..=1.0
    pub linear_gain: f32,
    pub amp_veltrack: f32, // 0.0..=1.0
    pub attack_sec: f32,
    pub release_sec: f32,
    pub sample_start: usize,
    pub head_frames: usize,
    pub tail_start: usize,
    pub total_frames: usize,
    pub loop_enabled: bool,
    pub virtual_loop_start: usize,
    pub virtual_loop_end: usize,
    pub is_no_damper: bool,
}

impl SamplerZone {
    #[inline(always)]
    pub fn physical_frame(&self, virtual_frame: usize) -> usize {
        if virtual_frame < self.head_frames {
            self.sample_start + virtual_frame
        } else {
            self.tail_start + (virtual_frame - self.head_frames)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Voice {
    active: bool,
    key_held: bool,
    is_no_damper: bool,
    is_steal_fading: bool,
    loop_enabled: bool,
    note: u8,
    channel: u8,
    release_velocity: u8,
    zone_index: usize,
    age: u64,
    pos: f64,
    step: f64,
    total_frames: usize,
    end_fade_start: f64,
    loop_start: usize,
    loop_end: usize,
    gain_l: f32,
    gain_r: f32,
    attack_gain: f32,
    attack_inc: f32,
    env_gain: f32,
    steal_fade_gain: f32,
    release_sec_override: f32,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            active: false,
            key_held: false,
            is_no_damper: false,
            is_steal_fading: false,
            loop_enabled: false,
            note: 60,
            channel: 0,
            release_velocity: 64,
            zone_index: 0,
            age: 0,
            pos: 0.0,
            step: 1.0,
            total_frames: 0,
            end_fade_start: 0.0,
            loop_start: 0,
            loop_end: 0,
            gain_l: 0.0,
            gain_r: 0.0,
            attack_gain: 0.0,
            attack_inc: 0.0,
            env_gain: 1.0,
            steal_fade_gain: 1.0,
            release_sec_override: 0.22,
        }
    }
}

/// Lock-free, allocation-free polyphonic PCM render kernel shared by SFZ and EXS24 backends.
pub(crate) struct PolyphonicSamplerKernel {
    pub profile: SamplerProfile,
    pub render_sample_rate: f64,
    pub banks: Vec<Arc<SampleBacking>>,
    pub zones: Vec<SamplerZone>,
    voices: [Voice; MAX_POLYPHONY_VOICES],
    voice_age_counter: u64,
    sustain_target: f32,
    sustain_current: f32,
    expression_target: f32,
    expression_current: f32,
    pitch_bend_target: f32,
    pitch_bend_current: f32,
    pitch_bend_range_semi: f64,
    lp_state_l: f32,
    lp_state_r: f32,
    steal_fade_dec: f32,
    end_fade_frames: f64,
    active_voice_count: usize,
    total_memory_bytes: u64,
    any_mlocked: bool,
}

impl PolyphonicSamplerKernel {
    pub fn new(
        profile: SamplerProfile,
        render_sample_rate: u32,
        banks: Vec<Arc<SampleBacking>>,
        zones: Vec<SamplerZone>,
    ) -> Self {
        let sr = (render_sample_rate.max(8_000)) as f64;
        let steal_fade_dec = 1.0 / (sr as f32 * 0.012).max(64.0);
        let end_fade_frames = (sr * 0.045).max(256.0);
        let total_memory_bytes = banks.iter().map(|b| b.memory_bytes()).sum();
        let any_mlocked = !banks.is_empty() && banks.iter().all(|b| b.is_mlocked());

        Self {
            profile,
            render_sample_rate: sr,
            banks,
            zones,
            voices: [Voice::default(); MAX_POLYPHONY_VOICES],
            voice_age_counter: 0,
            sustain_target: 0.0,
            sustain_current: 0.0,
            expression_target: 1.0,
            expression_current: 1.0,
            pitch_bend_target: 0.0,
            pitch_bend_current: 0.0,
            pitch_bend_range_semi: 2.0,
            lp_state_l: 0.0,
            lp_state_r: 0.0,
            steal_fade_dec,
            end_fade_frames,
            active_voice_count: 0,
            total_memory_bytes,
            any_mlocked,
        }
    }

    pub fn sustain_value(&self) -> f32 {
        self.sustain_target
    }

    pub fn active_voices(&self) -> usize {
        self.active_voice_count
    }

    pub fn zone_count(&self) -> usize {
        self.zones.len()
    }

    pub fn memory_bytes(&self) -> u64 {
        self.total_memory_bytes
    }

    pub fn mlocked(&self) -> bool {
        self.any_mlocked
    }

    pub fn set_sustain(&mut self, value: f32) {
        self.sustain_target = value.clamp(0.0, 1.0);
    }

    pub fn set_expression(&mut self, value: f32) {
        self.expression_target = value.clamp(0.0, 1.0);
    }

    pub fn set_pitch_bend(&mut self, value: f32) {
        self.pitch_bend_target = value.clamp(-1.0, 1.0);
    }

    pub fn all_notes_off(&mut self) {
        self.sustain_target = 0.0;
        for v in &mut self.voices {
            if v.active {
                v.key_held = false;
                v.is_steal_fading = true;
            }
        }
    }

    pub fn note_off(&mut self, channel: u8, midi: u8, release_velocity: u8) {
        let n = midi.min(127);
        for v in &mut self.voices {
            if v.active && v.key_held && v.note == n && v.channel == channel {
                v.key_held = false;
                v.release_velocity = release_velocity.min(127);
            }
        }
    }

    pub fn trigger_zone(&mut self, zone_index: usize, channel: u8, midi: u8, velocity: u8, layer_weight: f32) {
        {
            let Some(z) = self.zones.get(zone_index) else {
                return;
            };
            if z.total_frames <= 4 || z.sample_bank_index >= self.banks.len() {
                return;
            }
        }

        // Cleanly damp excess already-released same-note voices on rapid repetitions.
        let mut released_same = 0usize;
        let mut oldest_idx = None;
        let mut oldest_age = u64::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == midi && v.channel == channel && !v.key_held && v.age < oldest_age {
                released_same += 1;
                oldest_age = v.age;
                oldest_idx = Some(i);
            }
        }
        if released_same >= 2
            && let Some(idx) = oldest_idx
        {
            self.voices[idx].is_steal_fading = true;
        }

        if self.profile == SamplerProfile::Erhu {
            for v in &mut self.voices {
                if v.active && v.note == midi && v.channel == channel {
                    v.key_held = false;
                    v.is_steal_fading = true;
                }
            }
        }

        let slot = self.allocate_voice_slot();
        self.voice_age_counter = self.voice_age_counter.wrapping_add(1);
        let z = &self.zones[zone_index];

        let vel_norm = (velocity.clamp(1, 127) as f32) / 127.0;
        let vel_exp = match self.profile {
            SamplerProfile::ConcertGrand => 1.80,
            SamplerProfile::Erhu | SamplerProfile::Guzheng => 1.35,
            SamplerProfile::Standard => 1.50,
        };
        let vel_shaped = vel_norm.powf(vel_exp);
        let vel_gain = (1.0 - z.amp_veltrack) + z.amp_veltrack * vel_shaped;

        let headroom = match self.profile {
            SamplerProfile::ConcertGrand => 0.44,
            SamplerProfile::Erhu => 0.56,
            SamplerProfile::Guzheng => 0.48,
            SamplerProfile::Standard => 0.50,
        };

        let base_gain = vel_gain * headroom * z.linear_gain * layer_weight;
        let pan = z.pan.clamp(-1.0, 1.0);
        let pan_angle = (pan + 1.0) * 0.25 * std::f32::consts::PI;
        let gain_l = base_gain * pan_angle.cos() * std::f32::consts::SQRT_2;
        let gain_r = base_gain * pan_angle.sin() * std::f32::consts::SQRT_2;

        let semitone_diff = ((midi as i32 - z.root_key) as f64) * (z.pitch_keytrack as f64)
            + (z.coarse_tune_semitones as f64)
            + (z.fine_tune_cents as f64) / 100.0;
        let step = (z.sample_rate / self.render_sample_rate) * 2.0_f64.powf(semitone_diff / 12.0);

        let default_attack = match self.profile {
            SamplerProfile::Erhu => 0.008,
            _ => 0.0015,
        };
        let attack_sec = if z.attack_sec > 0.0 { z.attack_sec } else { default_attack };
        let attack_samples = ((self.render_sample_rate as f32) * attack_sec).max(16.0);

        let end_fade_frames = self.end_fade_frames.min((z.total_frames as f64) * 0.25);
        let is_no_damper = z.is_no_damper
            || (self.profile == SamplerProfile::ConcertGrand && midi >= 92);

        self.voices[slot] = Voice {
            active: true,
            key_held: true,
            is_no_damper,
            is_steal_fading: false,
            loop_enabled: z.loop_enabled && z.virtual_loop_end > z.virtual_loop_start + 32,
            note: midi,
            channel,
            release_velocity: 64,
            zone_index,
            age: self.voice_age_counter,
            pos: 0.0,
            step,
            total_frames: z.total_frames,
            end_fade_start: ((z.total_frames.saturating_sub(1)) as f64 - end_fade_frames).max(0.0),
            loop_start: z.virtual_loop_start,
            loop_end: z.virtual_loop_end,
            gain_l,
            gain_r,
            attack_gain: 0.0,
            attack_inc: 1.0 / attack_samples,
            env_gain: 1.0,
            steal_fade_gain: 1.0,
            release_sec_override: z.release_sec.max(0.025),
        };
    }

    fn allocate_voice_slot(&mut self) -> usize {
        let mut first_free = None;
        let mut active_count = 0usize;
        for (i, v) in self.voices.iter().enumerate() {
            if !v.active {
                if first_free.is_none() {
                    first_free = Some(i);
                }
            } else {
                active_count += 1;
            }
        }

        if active_count >= MAX_POLYPHONY_VOICES.saturating_sub(4) {
            let mut fade_idx = None;
            let mut best_score = f32::MAX;
            for (i, v) in self.voices.iter().enumerate() {
                if v.active && !v.is_steal_fading {
                    let amp = v.env_gain * v.gain_l.abs().max(v.gain_r.abs());
                    let bias = if !v.key_held { 0.25 } else { 1.0 };
                    let score = amp * bias;
                    if score < best_score {
                        best_score = score;
                        fade_idx = Some(i);
                    }
                }
            }
            if let Some(idx) = fade_idx {
                self.voices[idx].is_steal_fading = true;
            }
        }

        if let Some(slot) = first_free {
            return slot;
        }

        let mut best_slot = 0usize;
        let mut best_score = f32::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            let amp = v.env_gain * v.gain_l.abs().max(v.gain_r.abs()) * v.steal_fade_gain;
            let bias = if v.is_steal_fading {
                0.05
            } else if !v.key_held {
                0.25
            } else {
                1.0
            };
            let score = amp * bias;
            if score < best_score {
                best_score = score;
                best_slot = i;
            }
        }
        best_slot
    }

    /// Lock-free, allocation-free stereo rendering overwriting `left` and `right`.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        let frame_count = left.len().min(right.len());
        left[..frame_count].fill(0.0);
        right[..frame_count].fill(0.0);
        if frame_count == 0 {
            return;
        }

        let block_step = (frame_count as f32 / (self.render_sample_rate as f32 * 0.004)).min(1.0);
        self.sustain_current += (self.sustain_target - self.sustain_current) * block_step;
        if (self.sustain_target - self.sustain_current).abs() < 0.0005 {
            self.sustain_current = self.sustain_target;
        }

        self.pitch_bend_current +=
            (self.pitch_bend_target - self.pitch_bend_current) * (block_step * 2.0).min(1.0);
        if (self.pitch_bend_target - self.pitch_bend_current).abs() < 0.0005 {
            self.pitch_bend_current = self.pitch_bend_target;
        }

        let pitch_ratio_scale = if self.pitch_bend_current.abs() > 0.0005 {
            2.0_f64.powf((self.pitch_bend_current as f64) * self.pitch_bend_range_semi / 12.0)
        } else {
            1.0
        };

        let sr_f = self.render_sample_rate as f32;
        let inv_end_fade = 1.0 / (self.end_fade_frames as f32).max(1.0);
        let mut active_count = 0usize;

        for v in &mut self.voices {
            if !v.active {
                continue;
            }
            let Some(z) = self.zones.get(v.zone_index) else {
                v.active = false;
                continue;
            };
            let Some(bank) = self.banks.get(z.sample_bank_index) else {
                v.active = false;
                continue;
            };

            let mut damper_coeff = 1.0_f32;
            if !v.key_held && !v.is_no_damper && !v.is_steal_fading {
                match self.profile {
                    SamplerProfile::ConcertGrand => {
                        if self.sustain_current < 0.80 {
                            let base_sec = base_damper_seconds(v.note);
                            let rel_factor = 1.16 - 0.32 * (v.release_velocity as f32 / 127.0);
                            let u = (self.sustain_current / 0.80).clamp(0.0, 1.0);
                            let effective_sec = base_sec * rel_factor * 16.0_f32.powf(u * u);
                            damper_coeff = (-6.907_755 / (effective_sec * sr_f).max(0.025 * sr_f)).exp();
                        }
                    }
                    SamplerProfile::Erhu => {
                        let erhu_rel_sec = 0.16 + 0.34 * self.sustain_current;
                        damper_coeff = (-6.907_755 / (erhu_rel_sec * sr_f).max(0.035 * sr_f)).exp();
                    }
                    SamplerProfile::Guzheng => {
                        if self.sustain_current < 0.05 {
                            damper_coeff = (-6.907_755 / (0.20 * sr_f).max(0.04 * sr_f)).exp();
                        } else if self.sustain_current < 0.25 {
                            let gz_sec = 0.85 + 3.0 * ((self.sustain_current - 0.05) / 0.20);
                            damper_coeff = (-6.907_755 / (gz_sec * sr_f).max(0.15 * sr_f)).exp();
                        }
                    }
                    SamplerProfile::Standard => {
                        if self.sustain_current < 0.65 {
                            let rel_sec = v.release_sec_override.max(0.04);
                            damper_coeff = (-6.907_755 / (rel_sec * sr_f).max(16.0)).exp();
                        }
                    }
                }
            }

            let step = v.step * pitch_ratio_scale;
            let total_frames = v.total_frames;
            let max_pos = (total_frames.saturating_sub(1)) as f64;
            let loop_len = v.loop_end.saturating_sub(v.loop_start);
            let xfade_frames = LOOP_CROSSFADE_FRAMES.min(loop_len / 2).max(16);
            let loop_on = v.loop_enabled && v.key_held && loop_len > xfade_frames;
            let loop_start_d = v.loop_start as f64;
            let loop_end_d = v.loop_end as f64;
            let loop_len_d = loop_len as f64;
            let xfade_start_d = v.loop_end.saturating_sub(xfade_frames) as f64;
            let inv_xfade = 1.0 / xfade_frames as f32;

            let mut pos = v.pos;
            let mut attack_gain = v.attack_gain;
            let mut env_gain = v.env_gain;
            let mut steal_gain = v.steal_fade_gain;
            let mut still_alive = true;

            for f in 0..frame_count {
                if loop_on && pos >= loop_end_d {
                    pos -= loop_len_d;
                }
                if pos >= max_pos {
                    still_alive = false;
                    break;
                }

                if attack_gain < 1.0 {
                    attack_gain = (attack_gain + v.attack_inc).min(1.0);
                }

                if damper_coeff < 1.0 {
                    env_gain *= damper_coeff;
                    if env_gain < 0.00018 {
                        still_alive = false;
                        break;
                    }
                }

                if v.is_steal_fading {
                    steal_gain -= self.steal_fade_dec;
                    if steal_gain <= 0.0 {
                        still_alive = false;
                        break;
                    }
                }

                let mut tail_fade = 1.0_f32;
                if !loop_on && pos > v.end_fade_start {
                    tail_fade = ((max_pos - pos) as f32 * inv_end_fade).clamp(0.0, 1.0);
                }

                let i1 = pos as usize;
                let frac = (pos - i1 as f64) as f32;
                let i0 = i1.saturating_sub(1);
                let i2 = (i1 + 1).min(total_frames - 1);
                let i3 = (i1 + 2).min(total_frames - 1);

                let (l0, r0) = bank.read_stereo_frame(z.physical_frame(i0));
                let (l1, r1) = bank.read_stereo_frame(z.physical_frame(i1));
                let (l2, r2) = bank.read_stereo_frame(z.physical_frame(i2));
                let (l3, r3) = bank.read_stereo_frame(z.physical_frame(i3));

                let mut s_l = hermite4(l0, l1, l2, l3, frac);
                let mut s_r = hermite4(r0, r1, r2, r3, frac);

                if loop_on && pos >= xfade_start_d {
                    let alpha = ((pos - xfade_start_d) as f32 * inv_xfade).clamp(0.0, 1.0);
                    let wrap_pos = loop_start_d + (pos - xfade_start_d);
                    let wi1 = (wrap_pos as usize).min(total_frames - 1);
                    let wfrac = (wrap_pos - wi1 as f64) as f32;
                    let wi0 = wi1.saturating_sub(1);
                    let wi2 = (wi1 + 1).min(total_frames - 1);
                    let wi3 = (wi1 + 2).min(total_frames - 1);

                    let (wl0, wr0) = bank.read_stereo_frame(z.physical_frame(wi0));
                    let (wl1, wr1) = bank.read_stereo_frame(z.physical_frame(wi1));
                    let (wl2, wr2) = bank.read_stereo_frame(z.physical_frame(wi2));
                    let (wl3, wr3) = bank.read_stereo_frame(z.physical_frame(wi3));
                    let ws_l = hermite4(wl0, wl1, wl2, wl3, wfrac);
                    let ws_r = hermite4(wr0, wr1, wr2, wr3, wfrac);

                    s_l = s_l * (1.0 - alpha) + ws_l * alpha;
                    s_r = s_r * (1.0 - alpha) + ws_r * alpha;
                }

                let env = attack_gain * env_gain * steal_gain * tail_fade;
                left[f] += s_l * v.gain_l * env;
                right[f] += s_r * v.gain_r * env;

                pos += step;
            }

            v.pos = pos;
            v.attack_gain = attack_gain;
            v.env_gain = env_gain;
            v.steal_fade_gain = steal_gain;
            v.active = still_alive;
            if still_alive {
                active_count += 1;
            }
        }

        // Smooth continuous CC11 expression & subtle acoustic brightness warmth.
        let mut expr_cur = self.expression_current;
        let expr_tgt = self.expression_target;
        let mut lp_l = self.lp_state_l;
        let mut lp_r = self.lp_state_r;

        for f in 0..frame_count {
            expr_cur += (expr_tgt - expr_cur) * 0.0022;
            let expr_gain = expr_cur.clamp(0.0, 1.0).powf(1.35);

            let mut s_l = left[f] * expr_gain;
            let mut s_r = right[f] * expr_gain;

            if expr_cur < 0.98 {
                let lp_alpha = 0.14 + 0.86 * expr_cur * expr_cur;
                lp_l += lp_alpha * (s_l - lp_l);
                lp_r += lp_alpha * (s_r - lp_r);
                s_l = lp_l;
                s_r = lp_r;
            } else {
                lp_l = s_l;
                lp_r = s_r;
            }

            left[f] = if s_l.is_finite() { s_l } else { 0.0 };
            right[f] = if s_r.is_finite() { s_r } else { 0.0 };
        }

        self.expression_current = expr_cur;
        self.lp_state_l = lp_l;
        self.lp_state_r = lp_r;
        self.active_voice_count = active_count;
    }
}

#[inline(always)]
fn base_damper_seconds(note: u8) -> f32 {
    if note <= 28 {
        0.19
    } else if note <= 40 {
        0.17
    } else if note <= 91 {
        0.15 - 0.05 * ((note as f32 - 41.0) / 50.0)
    } else {
        0.12
    }
}

#[inline(always)]
fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}
