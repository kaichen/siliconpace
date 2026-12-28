use super::*;

// RIFF AVI and OpenDML continuation lists. Skip video chunks by seeking.
#[derive(Default)]
struct Track {
    number: usize,
    streams: usize,
    format: Vec<u8>,
    audio: bool,
}

impl Track {
    fn walk(&mut self, input: &mut Source, out: &mut Sink, end: u64, depth: u8) -> Result<()> {
        if depth > 8 {
            return Err("nested AVI lists".into());
        }
        let mut head = [0; 8];
        while input.stream_position()? + 8 <= end {
            input.read_exact(&mut head)?;
            let n = u32le(&head[4..]) as u64;
            let next = input.stream_position()? + n;
            if next > end {
                return Err("truncated AVI chunk".into());
            }
            match &head[..4] {
                b"RIFF" | b"LIST" if n >= 4 => {
                    let mut kind = [0; 4];
                    input.read_exact(&mut kind)?;
                    if &kind == b"strl" {
                        self.audio = false;
                        self.streams += 1;
                    }
                    if matches!(
                        &kind,
                        b"AVI " | b"AVIX" | b"hdrl" | b"strl" | b"movi" | b"rec "
                    ) {
                        self.walk(input, out, next, depth + 1)?;
                    }
                }
                b"strh" if n >= 4 && self.format.is_empty() && self.streams != 0 => {
                    let mut kind = [0; 4];
                    input.read_exact(&mut kind)?;
                    self.audio = &kind == b"auds";
                }
                b"strf" if self.audio && self.format.is_empty() && (16..=65536).contains(&n) => {
                    self.number = self.streams - 1;
                    self.format.resize(n as usize, 0);
                    input.read_exact(&mut self.format)?;
                    if matches!(u16le(&self.format), 1 | 3) {
                        out.write_all(&[0; 44])?;
                    }
                }
                id if &id[2..] == b"wb"
                    && !self.format.is_empty()
                    && id[..2].iter().all(u8::is_ascii_digit)
                    && usize::from((id[0] - b'0') * 10 + id[1] - b'0') == self.number
                    && n > 0 =>
                {
                    match u16le(&self.format) {
                        1 | 3 | 0x50 | 0x55 | 0x2000 => {
                            if std::io::copy(&mut input.take(n), out)? != n {
                                return Err("truncated AVI audio".into());
                            }
                        }
                        0xff if self.format.len() >= 20 && n <= 8184 => {
                            let mut data = vec![0; n as usize];
                            input.read_exact(&mut data)?;
                            adts(out, &self.format[18..], &data)?;
                        }
                        _ => return Err("unsupported AVI audio".into()),
                    }
                }
                _ => (),
            }
            input.seek(SeekFrom::Start(next + (n & 1)))?;
        }
        Ok(())
    }
}

pub(super) fn extract(input: &mut Source, out: &mut Sink) -> Result<()> {
    let mut t = Track::default();
    let end = input.get_ref().metadata()?.len();
    t.walk(input, out, end, 0)?;
    let f = &t.format;
    if f.is_empty() || out.stream_position()? == 0 {
        return Err("missing AVI audio".into());
    }
    if matches!(u16le(f), 1 | 3) {
        wave_header(
            out,
            u32le(&f[4..]),
            u16le(&f[2..]),
            u16le(&f[14..]),
            u16le(f) == 3,
        )?;
    }
    Ok(())
}
