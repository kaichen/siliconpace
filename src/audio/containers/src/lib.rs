//! Extract the first audio track only. The caller hands us two private file
//! descriptors. Paths, playlists and embedded URLs never enter the demuxers.
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::fd::FromRawFd;

mod avi;
mod matroska;
mod wma;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Source = BufReader<File>;
type Sink = BufWriter<File>;
fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn u64le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

fn wave_header(out: &mut Sink, rate: u32, channels: u16, bits: u16, float: bool) -> Result<()> {
    if !(1000..=384000).contains(&rate)
        || !(1..=32).contains(&channels)
        || !matches!(bits, 8 | 16 | 24 | 32)
    {
        return Err("bad PCM format".into());
    }
    let stride = channels * (bits / 8);
    let size = out.stream_position()?.max(44) - 44;
    if size > u64::from(u32::MAX) - 36 || !size.is_multiple_of(u64::from(stride)) {
        return Err("bad PCM length".into());
    }
    out.rewind()?;
    out.write_all(b"RIFF")?;
    out.write_all(&(36 + size as u32).to_le_bytes())?;
    out.write_all(b"WAVEfmt \x10\0\0\0")?;
    out.write_all(&(if float { 3u16 } else { 1u16 }).to_le_bytes())?;
    out.write_all(&channels.to_le_bytes())?;
    out.write_all(&rate.to_le_bytes())?;
    out.write_all(&(rate * u32::from(stride)).to_le_bytes())?;
    out.write_all(&stride.to_le_bytes())?;
    out.write_all(&bits.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&(size as u32).to_le_bytes())?;
    Ok(())
}

// AAC packet payloads in Matroska / AVI have no transport headers. Supply an
// ADTS header so AudioToolbox can decode the original AAC frames directly.
fn adts(out: &mut Sink, config: &[u8], data: &[u8]) -> Result<()> {
    if config.len() < 2 || data.len() > 8184 {
        return Err("bad AAC packet".into());
    }
    let object = config[0] >> 3;
    let rate = (config[0] & 7) << 1 | config[1] >> 7;
    let ch = (config[1] >> 3) & 15;
    if !(1..=4).contains(&object) || rate > 12 || ch > 7 {
        return Err("bad AAC config".into());
    }
    let n = data.len() + 7;
    out.write_all(&[
        0xff,
        0xf1,
        (object - 1) << 6 | rate << 2 | ch >> 2,
        ch << 6 | (n >> 11) as u8,
        (n >> 3) as u8,
        (n as u8) << 5 | 0x1f,
        0xfc,
    ])?;
    out.write_all(data)?;
    Ok(())
}

// Core Audio can report EOF after just the first Ogg page of a FLAC
// track. Remove the Ogg mapping header and preserve the native FLAC
// metadata and frames, stopping at the end of the first logical stream.
fn ogg_flac(input: Source, out: &mut Sink) -> Result<()> {
    let mut reader = ogg::reading::PacketReader::new(input);
    let first = reader.read_packet_expected()?;
    if !first.data.starts_with(b"\x7fFLAC\x01\x00") || first.data.get(9..13) != Some(b"fLaC") {
        return Err("invalid Ogg FLAC header".into());
    }
    out.write_all(&first.data[9..])?;
    loop {
        let packet = reader.read_packet_expected()?;
        if packet.stream_serial() == first.stream_serial() {
            out.write_all(&packet.data)?;
            if packet.last_in_stream() {
                return Ok(());
            }
        }
    }
}

// Counts in the reader's 16 kHz mono timeline. Zero frames means read to EOF.
#[repr(C)]
#[derive(Default)]
pub struct AudioTrim {
    skip: u32,
    frames: u32,
}

fn extract(src: File, dst: File, limit: u32, trim: &mut AudioTrim) -> Result<()> {
    let mut input = BufReader::new(src);
    let mut out = BufWriter::new(dst);
    let mut header = [0; 12];
    input.read_exact(&mut header)?;
    input.rewind()?;
    match &header[..4] {
        b"\x1a\x45\xdf\xa3" => matroska::extract(input, &mut out, trim)?,
        b"OggS" => ogg_flac(input, &mut out)?,
        b"RIFF" if &header[8..] == b"AVI " => avi::extract(&mut input, &mut out)?,
        b"\x30\x26\xb2\x75" => wma::extract(&mut input, &mut out, limit)?,
        _ => return Err("unknown container".into()),
    }
    out.flush()?;
    Ok(())
}

/// Extract the first audio stream into a new, seekable file.
///
/// # Safety
/// Pass two distinct, open descriptors. The caller transfers ownership of both
/// and must not use or close either descriptor after the call. Provide an
/// exclusively owned writable AudioTrim for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sp_extract_audio(
    src: i32,
    dst: i32,
    max_seconds: u32,
    trim: &mut AudioTrim,
) -> i32 {
    let (input, output) = unsafe { (File::from_raw_fd(src), File::from_raw_fd(dst)) };
    *trim = AudioTrim::default();
    match extract(input, output, max_seconds, trim) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("Audio extraction failed: {err}");
            1
        }
    }
}
