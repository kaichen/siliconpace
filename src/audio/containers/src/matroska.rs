use super::*;
use matroska_demuxer::{Frame, MatroskaFile, TrackType};
use ogg::writing::{
    PacketWriteEndInfo::{EndPage, EndStream},
    PacketWriter,
};

fn xiph_headers(mut b: &[u8]) -> Result<[&[u8]; 3]> {
    if b.first() != Some(&2) {
        return Err("missing Vorbis headers".into());
    }
    b = &b[1..];
    let mut lengths = [0, 0];
    for n in &mut lengths {
        loop {
            let (&x, rest) = b.split_first().ok_or("short Xiph lace")?;
            *n += usize::from(x);
            b = rest;
            if x != 255 {
                break;
            }
        }
    }
    let (id, tail) = b.split_at_checked(lengths[0]).ok_or("bad Vorbis ID")?;
    let (comment, setup) = tail
        .split_at_checked(lengths[1])
        .ok_or("bad Vorbis setup")?;
    Ok([id, comment, setup])
}

// RFC 6716 section 3.1. Each Ogg granule counts decoded samples at 48 kHz.
fn opus_samples(data: &[u8]) -> Result<u64> {
    let toc = *data.first().ok_or("empty Opus packet")?;
    let samples = match toc >> 3 {
        0..=11 => [480, 960, 1920, 2880][usize::from(toc >> 3 & 3)],
        12..=15 => [480, 960][usize::from(toc >> 3 & 1)],
        _ => 120 << (toc >> 3 & 3),
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u64::from(data.get(1).ok_or("short Opus packet")? & 63),
    };
    if count == 0 || count * samples > 5760 {
        return Err("invalid Opus duration".into());
    }
    Ok(count * samples)
}

pub(super) fn extract(input: Source, output: &mut Sink, trim: &mut AudioTrim) -> Result<()> {
    let mut mkv = MatroskaFile::open(input)?;
    let t = mkv
        .tracks()
        .iter()
        .find(|t| t.track_type() == TrackType::Audio)
        .ok_or("no audio track")?;
    let number = t.track_number().get();
    let codec = t.codec_id().to_string();
    let private = t.codec_private().unwrap_or_default().to_vec();
    let audio = t.audio().ok_or("missing audio format")?;
    let rate = audio.sampling_frequency() as u32;
    let channels = u16::try_from(audio.channels().get())?;
    let depth = audio.bit_depth().map(|n| n.get()).unwrap_or(16) as u16;
    if !(1..=32).contains(&channels) || !(1000..=384000).contains(&rate) {
        return Err("invalid audio format".into());
    }
    // ADTS and bare MPEG frames cannot carry Matroska's CodecDelay.
    // AudioToolbox already accounts for the Layer III synthesis delay.
    let delay = t.codec_delay().unwrap_or(0) as f64 / 1e9;
    let start = match codec.as_str() {
        c if c.starts_with("A_AAC") => delay,
        "A_MPEG/L3" => (delay - 529. / rate as f64).max(0.),
        _ => 0.,
    };
    if start > 1. {
        return Err("invalid codec delay".into());
    }
    let scale = mkv.info().timestamp_scale().get() as f64 / 1e9;
    let duration = mkv.info().duration().map(|t| t * scale);
    let mut f = Frame::default();
    let mut next = || -> Result<Option<Frame>> {
        while mkv.next_frame(&mut f)? {
            if f.track == number {
                return Ok(Some(std::mem::take(&mut f)));
            }
        }
        Ok(None)
    };
    let mut packet = next()?.ok_or("missing audio frames")?;
    if matches!(codec.as_str(), "A_OPUS" | "A_VORBIS") {
        let opus = codec == "A_OPUS";
        let mut ogg = PacketWriter::new(output);
        if opus {
            if !private.starts_with(b"OpusHead") || private.len() < 19 {
                return Err("missing Opus ID".into());
            }
            ogg.write_packet(private, 1, EndPage, 0)?;
            ogg.write_packet(
                &b"OpusTags\x00\x00\x00\x00\x00\x00\x00\x00"[..],
                1,
                EndPage,
                0,
            )?;
        } else {
            for header in xiph_headers(&private)? {
                ogg.write_packet(header.to_vec(), 1, EndPage, 0)?;
            }
        }
        let mut position = 0;
        loop {
            let following = next()?;
            let time = following
                .as_ref()
                .map(|f| f.timestamp as f64 * scale)
                .or(duration);
            let end = if opus {
                let samples = opus_samples(&packet.data)?;
                // A partial last block carries fewer samples than its Opus packet.
                let valid = if following.is_none() {
                    packet
                        .duration
                        .map(|n| (n as f64 * scale * 48000.).round() as u64)
                        .unwrap_or(samples)
                        .min(samples)
                } else {
                    samples
                };
                position + valid
            } else {
                time.map(|t| (t * rate as f64).round() as u64)
                    .unwrap_or(position + 1024)
                    .max(position)
            };
            position = end;
            let flag = if following.is_none() {
                EndStream
            } else {
                EndPage
            };
            ogg.write_packet(packet.data, 1, flag, position)?;
            let Some(p) = following else {
                break;
            };
            packet = p;
        }
        return Ok(());
    }
    trim.skip = (16000. * start).round() as u32;
    let first = packet.timestamp;
    let pcm = matches!(codec.as_str(), "A_PCM/INT/LIT" | "A_PCM/FLOAT/IEEE");
    if pcm {
        output.write_all(&[0; 44])?;
    }
    if codec == "A_FLAC" {
        output.write_all(&private)?;
    }
    loop {
        match codec.as_str() {
            c if c.starts_with("A_AAC") => adts(output, &private, &packet.data)?,
            "A_FLAC" | "A_MPEG/L3" | "A_MPEG/L2" | "A_AC3" | "A_EAC3" | "A_PCM/INT/LIT"
            | "A_PCM/FLOAT/IEEE" => output.write_all(&packet.data)?,
            _ => return Err("unsupported Matroska audio track".into()),
        }
        let Some(p) = next()? else {
            break;
        };
        packet = p;
    }
    if pcm {
        wave_header(output, rate, channels, depth, codec.ends_with("IEEE"))?;
    }
    // Only a declared final block duration establishes a presentation end.
    // Movie duration can include unrelated video frames or an empty tail.
    if (codec == "A_MPEG/L3" || codec.starts_with("A_AAC"))
        && let Some(valid) = packet.duration.filter(|n| *n > 0)
    {
        let ticks = packet.timestamp.saturating_sub(first).saturating_add(valid);
        trim.frames = (16000. * (ticks as f64 * scale - delay)).round() as u32;
    }
    Ok(())
}
