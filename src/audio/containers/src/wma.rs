//! Fixed-packet ASF, first mono/stereo WMA Standard track. Keep data objects
//! bounded even when a transport packet carries fragments of multiple streams.
use super::*;
use oxideav_wma::{
    Version, WmaHeader, packet::PacketAssembler, stream_config::StreamConfig,
    vendor_decode::BlockSynth, vendor_frame::FrameParser,
};

const HEADER: &[u8] = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c";
const FILE: &[u8] = b"\xa1\xdc\xab\x8c\x47\xa9\xcf\x11\x8e\xe4\x00\xc0\x0c\x20\x53\x65";
const STREAM: &[u8] = b"\x91\x07\xdc\xb7\xb7\xa9\xcf\x11\x8e\xe6\x00\xc0\x0c\x20\x53\x65";
const AUDIO: &[u8] = b"\x40\x9e\x69\xf8\x4d\x5b\xcf\x11\xa8\xfd\x00\x80\x5f\x5c\x44\x2b";
const DATA: &[u8] = b"\x36\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c";

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (front, tail) = b.split_at_checked(n).ok_or("truncated ASF packet")?;
    *b = tail;
    Ok(front)
}
fn field(b: &mut &[u8], code: u8) -> Result<usize> {
    Ok(match code & 3 {
        0 => 0,
        1 => take(b, 1)?[0] as usize,
        2 => u16le(take(b, 2)?) as usize,
        _ => u32le(take(b, 4)?) as usize,
    })
}

struct Audio {
    config: StreamConfig,
    synth: BlockSynth,
    stream: u8,
    align: usize,
    rate: u32,
    channels: u16,
    skip: usize,
    scale: f32,
    carry: Vec<u8>,
    frames: u64,
    limit: u64,
}
impl Audio {
    fn open(b: &[u8], stream: u8, max_seconds: u32) -> Result<Self> {
        if b.len() < 18 {
            return Err("invalid WAVEFORMATEX".into());
        }
        let version = Version::from_codec_id(u16le(b)).ok_or("unsupported WMA codec")?;
        let channels = u16le(&b[2..]);
        let rate = u32le(&b[4..]);
        let byte_rate = u32le(&b[8..]);
        let align = u16le(&b[12..]) as usize;
        let extra = b
            .get(18..18 + u16le(&b[16..]) as usize)
            .ok_or("short WMA config")?;
        if !(1..=2).contains(&channels)
            || !(8000..=50000).contains(&rate)
            || !(1..=500000).contains(&byte_rate)
            || align < 4
        {
            return Err("invalid WMA format".into());
        }
        let hdr = WmaHeader::parse(
            version,
            rate,
            channels as u8,
            byte_rate * 8,
            align as u16,
            extra,
        )?;
        let block = 1usize << hdr.frame_length_bits;
        let config = StreamConfig::derive(
            version,
            hdr.sample_rate,
            channels as u8,
            byte_rate,
            align as u16,
            hdr.flags2,
        )?;
        // v1 uses a different inverse transform normalization from v2.
        let scale = if version == Version::V1 {
            ((block / 2) as f32).sqrt()
        } else {
            1.
        };
        Ok(Self {
            synth: BlockSynth::new(&config),
            config,
            stream,
            align,
            rate,
            channels,
            skip: block * 2,
            scale,
            carry: Vec::new(),
            frames: 0,
            limit: u64::from(max_seconds) * u64::from(rate),
        })
    }

    fn pcm(&mut self, audio: &[Vec<f64>], out: &mut Sink) -> Result<()> {
        let frames = audio.first().map_or(0, Vec::len);
        if audio.len() != self.channels as usize || audio.iter().any(|ch| ch.len() != frames) {
            return Err("inconsistent WMA channels".into());
        }
        let skip = self.skip.min(frames);
        self.skip -= skip;
        self.frames += (frames - skip) as u64;
        let mut pcm = Vec::with_capacity((frames - skip) * 2 * audio.len());
        for i in skip..frames {
            for ch in audio {
                let x = ch[i] as f32 * self.scale * 32768.;
                pcm.extend_from_slice(&(x.round() as i16).to_le_bytes());
            }
        }
        out.write_all(&pcm)?;
        Ok(())
    }

    // A reservoir can carry the end of one packet into its successor.
    // Assemble just that pair. Seeking from the start of an ever-growing
    // bitstream for each packet would be quadratic on long recordings.
    fn decode(&mut self, out: &mut Sink) -> Result<()> {
        let mut packet = PacketAssembler::new(&self.config);
        let first = packet.push_packet(&self.carry[..self.align])?;
        if self.config.bit_reservoir && self.carry.len() >= 2 * self.align {
            packet.push_packet(&self.carry[self.align..2 * self.align])?;
        }
        let mut reader = packet.reader_at(first.frames_start_bit());
        let mut parser = FrameParser::new(&self.config, &[0, first.body_bits.into()]);
        for _ in 0..first.header.frame_count {
            let frame = parser.parse_frame(&mut reader)?;
            for block in &frame.blocks {
                let channels = self.synth.block(block);
                self.pcm(&channels, out)?;
            }
        }
        self.carry.drain(..self.align);
        Ok(())
    }
    fn payload(&mut self, bytes: &[u8], out: &mut Sink) -> Result<()> {
        self.carry.extend_from_slice(bytes);
        let needed = if self.config.bit_reservoir { 2 } else { 1 };
        while self.carry.len() >= needed * self.align && self.frames < self.limit {
            self.decode(out)?;
        }
        Ok(())
    }
    fn packet(&mut self, mut b: &[u8], out: &mut Sink) -> Result<()> {
        if b[0] & 128 != 0 {
            let n = usize::from(b[0] & 15);
            take(&mut b, 1 + n)?;
        }
        let start = b.len();
        let flags = take(&mut b, 1)?[0];
        let props = take(&mut b, 1)?[0];
        let len = field(&mut b, flags >> 5)?;
        field(&mut b, flags >> 1)?;
        let pad = field(&mut b, flags >> 3)?;
        take(&mut b, 6)?;
        let end = if len == 0 { start } else { len.min(start) };
        let usable = end
            .checked_sub(start - b.len() + pad)
            .ok_or("bad ASF padding")?;
        b = take(&mut b, usable)?;
        let multi = flags & 1 != 0;
        let layout = if multi { take(&mut b, 1)?[0] } else { 1 };
        for _ in 0..layout & 63 {
            let id = take(&mut b, 1)?[0] & 127;
            field(&mut b, props >> 4)?;
            field(&mut b, props >> 2)?;
            let replicated = field(&mut b, props)?;
            take(&mut b, replicated)?;
            let n = if multi {
                field(&mut b, layout >> 6)?
            } else {
                b.len()
            };
            let mut data = take(&mut b, n)?;
            if id != self.stream {
                continue;
            }
            if replicated == 1 {
                while !data.is_empty() {
                    let size = take(&mut data, 1)?[0] as usize;
                    self.payload(take(&mut data, size)?, out)?;
                }
            } else {
                self.payload(data, out)?;
            }
        }
        Ok(())
    }
}

pub(super) fn extract(input: &mut Source, out: &mut Sink, limit: u32) -> Result<()> {
    let mut head = [0; 30];
    input.read_exact(&mut head)?;
    let size = u64le(&head[16..]);
    if !head.starts_with(HEADER) || !(30..=16 * 1024 * 1024).contains(&size) {
        return Err("bad ASF header".into());
    }
    let mut header = vec![0; size as usize - 30];
    input.read_exact(&mut header)?;
    let mut b = header.as_slice();
    let mut format = None;
    let mut packet_size = 0;
    for _ in 0..u32le(&head[24..]) {
        let h = take(&mut b, 24)?;
        let n = u64le(&h[16..]).checked_sub(24).ok_or("bad ASF object")?;
        let chunk = take(&mut b, n as usize)?;
        if h.starts_with(FILE) && n >= 80 {
            packet_size = u32le(&chunk[72..]) as usize;
        } else if h.starts_with(STREAM) && n >= 54 && chunk.starts_with(AUDIO) && format.is_none() {
            let len = u32le(&chunk[40..]) as usize;
            let fmt = chunk.get(54..54 + len).ok_or("bad ASF stream")?;
            format = Some(Audio::open(fmt, chunk[48] & 127, limit)?);
        }
    }
    let mut audio = format.ok_or("no WMA audio")?;
    if !(16..=1048576).contains(&packet_size) {
        return Err("bad ASF packet size".into());
    }
    let mut data = [0; 50];
    input.read_exact(&mut data)?;
    let bytes = u64le(&data[16..]);
    if !data.starts_with(DATA) || bytes < 50 || bytes > input.get_ref().metadata()?.len() - size {
        return Err("bad ASF data object".into());
    }
    let mut packet = vec![0; packet_size];
    out.write_all(&[0; 44])?;
    for _ in 0..(bytes - 50) / packet_size as u64 {
        input.read_exact(&mut packet)?;
        audio.packet(&packet, out)?;
        // Preserve one extra second so the shared duration check can
        // distinguish a long file (413) from a broken stream (400).
        if audio.frames >= audio.limit {
            break;
        }
    }
    if audio.carry.len() >= audio.align && audio.frames < audio.limit {
        audio.decode(out)?;
    }
    let tail = audio.synth.flush();
    audio.pcm(&tail, out)?;
    if audio.frames == 0 {
        return Err("empty WMA stream".into());
    }
    wave_header(out, audio.rate, audio.channels, 16, false)
}
