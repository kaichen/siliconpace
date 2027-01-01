use crate::kernels::{ActRows, LinearMat};
use crate::Translator;
use std::ffi::{c_char, CStr, CString};
use std::slice;

#[repr(C)]
pub struct Pack {
    ptr: *const u8,
    len: usize,
}

#[no_mangle]
pub unsafe extern "C" fn pt_load(packs: &[Pack; 5]) -> *mut Translator {
    let [core, src, input, tgt, output] = packs
        .each_ref()
        .map(|p| slice::from_raw_parts(p.ptr, p.len));
    match Translator::from_bytes(core, src, input, tgt, output) {
        Ok(mut t) => {
            t.set_threads(4);
            Box::into_raw(Box::new(t))
        }
        Err(e) => {
            eprintln!("PaceTranslate: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pt_free(t: *mut Translator) {
    drop(Box::from_raw(t));
}

#[no_mangle]
pub unsafe extern "C" fn pt_translate(
    t: &mut Translator,
    inputs: *const *const c_char,
    outputs: *mut *mut c_char,
    count: usize,
    html: bool,
    beam: u32,
    mask: u16,
) {
    let options = crate::TranslateOptions {
        is_html: html,
        beam: beam as usize,
        ctrl_mask: mask,
        ..Default::default()
    };
    let texts: Vec<_> = slice::from_raw_parts(inputs, count)
        .iter()
        .map(|&p| CStr::from_ptr(p).to_string_lossy())
        .collect();
    // Use the same pool across independent segments or within one segment.
    // Never submit recursive jobs to a pool already occupied by the batch.
    let results = if count > 1 && !gpu() {
        let exec = t.exec.take();
        let out = crate::par::enter(exec.as_ref(), || {
            crate::par::map(count, count * 1_000_000, |i| {
                t.translate_with_options(&texts[i], options)
            })
        });
        t.exec = exec;
        out
    } else {
        texts
            .iter()
            .map(|text| t.translate_with_options(text, options))
            .collect()
    };
    for (out, result) in slice::from_raw_parts_mut(outputs, count)
        .iter_mut()
        .zip(results)
    {
        *out = CString::new(result).unwrap_or_default().into_raw();
    }
}

#[no_mangle]
pub unsafe extern "C" fn pt_release(s: *mut c_char) {
    drop(CString::from_raw(s));
}

// Borrowed packed matrices. Only immutable model weights may be cached by the host.
#[repr(C)]
struct Projection {
    weights: *const u8,
    scales: *const u16,
    output: *mut f32,
    n: u32,
    bits: u32,
    mul: f32,
    lut: [i8; 4],
}

#[cfg(not(test))]
extern "C" {
    fn pt_project(
        jobs: *const Projection,
        count: usize,
        q: *const i8,
        sa: *const f32,
        m: u32,
        k: u32,
        group: u32,
        packed: bool,
    ) -> bool;
    fn pt_tick();
    fn pt_gpu() -> bool;
}

pub fn tick() {
    #[cfg(not(test))]
    unsafe {
        pt_tick()
    }
}

// An ANE implementation may decline a language or sequence length. Each
// returned depth tap must contain ids.len() rows of d_model floats.
pub type AneEncoder = fn(&Translator, &[u32]) -> Option<Vec<Vec<f32>>>;
pub static ANE_ENCODER: std::sync::OnceLock<AneEncoder> = std::sync::OnceLock::new();

pub fn encode(t: &Translator, ids: &[u32]) -> Vec<Vec<f32>> {
    ANE_ENCODER
        .get()
        .and_then(|run| run(t, ids))
        .unwrap_or_else(|| t.enc.encode(&t.core, ids))
}

pub fn gpu() -> bool {
    #[cfg(test)]
    return false;
    #[cfg(not(test))]
    unsafe {
        pt_gpu()
    }
}

pub fn project(a: &ActRows, jobs: [(&LinearMat, &mut [f32]); 3]) -> bool {
    if jobs
        .iter()
        .any(|(w, out)| w.cols() != a.k || out.len() != a.m * w.rows())
    {
        return false;
    }
    dispatch(a, jobs.map(|(w, out)| (w, out.as_mut_ptr())))
}

pub fn ffn(
    a: &ActRows,
    gate: &LinearMat,
    up: &LinearMat,
    down: &LinearMat,
    out: &mut [f32],
) -> bool {
    if gate.cols() != a.k
        || up.cols() != a.k
        || gate.rows() != up.rows()
        || down.cols() != gate.rows()
        || down.cols() % 64 != 0
        || out.len() != a.m * down.rows()
    {
        return false;
    }
    // Null outputs stay in the command buffer as intermediate tensors.
    dispatch(
        a,
        [
            (gate, std::ptr::null_mut()),
            (up, std::ptr::null_mut()),
            (down, out.as_mut_ptr()),
        ],
    )
}

fn dispatch(a: &ActRows, jobs: [(&LinearMat, *mut f32); 3]) -> bool {
    if !gpu() || a.g != 64 || a.k % a.g != 0 {
        return false;
    }
    let mut projections = Vec::with_capacity(3);
    for (w, out) in jobs {
        if w.group_size() != a.g || w.rows() % 8 != 0 {
            return false;
        }
        let (weights, scales, bits, mul, lut, packed) = match w {
            LinearMat::Q4(x) => (&x.w, &x.s, 4, 16.0 * x.scale_mul, [0; 4], x.i8mm_layout),
            LinearMat::Q2Lut(x) => (
                &x.w,
                &x.s,
                2,
                x.scale_mul,
                x.lut_i8[..4].try_into().unwrap(),
                x.i8mm_layout,
            ),
            _ => return false,
        };
        if packed != a.i8mm_packed && a.m > 1 {
            return false;
        }
        projections.push(Projection {
            weights: weights.as_ptr(),
            scales: scales.as_ptr(),
            output: out,
            n: w.rows() as u32,
            bits,
            mul,
            lut,
        });
    }
    #[cfg(test)]
    return false;
    #[cfg(not(test))]
    unsafe {
        pt_project(
            projections.as_ptr(),
            projections.len(),
            a.q.as_ptr(),
            a.sa.as_ptr(),
            a.m as u32,
            a.k as u32,
            a.g as u32,
            crate::kernels::path() == crate::kernels::Path::I8mm,
        )
    }
}

#[cfg(test)]
#[test]
fn q4_and_tokenizer() {
    use crate::kernels::Quant4;
    use crate::tokenizer::{Tokenizer, NUM_RESERVED};
    let mut raw = vec![0, 0x3c];
    raw.extend([0xe0; 32]);
    let w = Quant4::from_q4_raw(1, 64, 64, &raw).unwrap();
    let mut row = [0.; 64];
    w.lookup_row(0, &mut row);
    assert!(row.chunks_exact(2).all(|x| x == [-7., 7.]));
    let mut offs = vec![0; NUM_RESERVED + 1];
    offs.extend([3, 4, 7]);
    let t = Tokenizer::from_arena(
        "▁a中".as_bytes().to_vec(),
        offs,
        vec![0.; NUM_RESERVED + 3],
        true,
    );
    assert!(t.encode("").is_empty());
    assert_eq!(t.decode(&t.encode("a中")), "a中");
    assert!(t.decode_strict(&[u32::MAX]).is_err());
}
