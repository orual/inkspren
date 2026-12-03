//! Opt-in Layer-5 residual tap (`INK_L5_TAP_DIR`) and overwrite injection
//! (`INK_L5_INJECT_FILE`) for Inkling 2 Mini audio/multimodal adapter training
//! and inference.
//!
//! Activated ONLY when the corresponding environment variable is set. Zero
//! overhead when disabled.
//!
//! Layer 5 (`visit.slot == 5`, `visit.layer == 5`) is the final pre-loop layer:
//! its output `h_5` (`[E = 2304]`) is the base input read by all three passes of
//! the Layers 6–17 looped core.
//!
//! Binary formats (little-endian):
//!   - Tap output (`l5_shard.bin`, magic `b"L5T1"`):
//!       [0..4]   magic   = b"L5T1"
//!       [4..8]   seq_len = u32
//!       [8..12]  hidden  = u32 (2304)
//!       [12..16] dtype   = u32 (0 = f16, 1 = f32)
//!       [16..]   h_5[pos, 0..2304] in chronological order `0..seq_len`
//!
//!   - Inject input (magic `b"L5I1"`):
//!       [0..4]   magic   = b"L5I1"
//!       [4..8]   n_rows  = u32
//!       [8..12]  hidden  = u32 (2304)
//!       [12..12 + 4*n_rows]                positions: [u32; n_rows]
//!       [12 + 4*n_rows .. + 4*n_rows*2304] vectors:   [f32; n_rows * 2304]

use crate::device::Device;
use crate::model::arena::Arena;
use crate::model::E;
use crate::Result;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Slot index of physical Layer 5 (the final pre-loop visit).
pub(crate) const L5_SLOT: usize = 5;

pub(crate) struct L5Tap {
    dir: PathBuf,
    seq_len: usize,
    use_f32: bool,
    // Chronological [seq_len * E] buffer (f16 bit patterns or raw f32 words)
    h5_f16: Vec<u16>,
    h5_f32: Vec<f32>,
    act_scratch: Vec<f32>,
}

impl L5Tap {
    /// Returns `Some(L5Tap)` iff `INK_L5_TAP_DIR` is set and non-empty.
    pub(crate) fn from_env(seq_len: usize) -> Option<Self> {
        let dir = std::env::var_os("INK_L5_TAP_DIR")?;
        if dir.is_empty() || seq_len == 0 {
            return None;
        }
        let use_f32 = std::env::var("INK_L5_TAP_DTYPE")
            .map(|v| v.eq_ignore_ascii_case("f32"))
            .unwrap_or(false);
        Some(Self {
            dir: PathBuf::from(dir),
            seq_len,
            use_f32,
            h5_f16: if use_f32 {
                Vec::new()
            } else {
                vec![0u16; seq_len * E]
            },
            h5_f32: if use_f32 {
                vec![0f32; seq_len * E]
            } else {
                Vec::new()
            },
            act_scratch: Vec::new(),
        })
    }

    /// Capture Layer-5 output `Arena::vec(out)` for all token positions in `positions`.
    /// Must be called RIGHT AFTER `visit.slot == 5` completes.
    pub(crate) fn record_l5(
        &mut self,
        device: &Device,
        positions: Range<usize>,
        arenas: Range<usize>,
        arena_stride: u32,
        out_vec: usize,
    ) -> Result<()> {
        let rows = positions.len();
        if rows == 0 {
            return Ok(());
        }
        let total_words = arenas.len();
        if self.act_scratch.len() < total_words {
            self.act_scratch.resize(total_words, 0.0);
        }
        device
            .stream
            .memcpy_dtoh(&device.active_act().slice(arenas), &mut self.act_scratch[..total_words])?;

        let stride = arena_stride as usize;
        let vec_off = Arena::vec(out_vec) as usize;
        let last = positions.end - 1;
        for pos in positions {
            if pos >= self.seq_len {
                continue;
            }
            // Physical rows run in reverse chronological order inside the chunk.
            let phys_row = if rows == 1 { 0 } else { last - pos };
            let src_start = phys_row * stride + vec_off;
            let src = &self.act_scratch[src_start..src_start + E];
            let dst_start = pos * E;
            if self.use_f32 {
                self.h5_f32[dst_start..dst_start + E].copy_from_slice(src);
            } else {
                let dst = &mut self.h5_f16[dst_start..dst_start + E];
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    *d = f32_to_f16(v);
                }
            }
        }
        Ok(())
    }

    /// Atomically write `l5_shard.bin` into `INK_L5_TAP_DIR`.
    pub(crate) fn finish_and_write(self) -> Result<()> {
        fs::create_dir_all(&self.dir)?;
        let tmp_path = self.dir.join("l5_shard.bin.tmp");
        let final_path = self.dir.join("l5_shard.bin");
        write_l5_shard(&tmp_path, self.seq_len, self.use_f32, &self.h5_f16, &self.h5_f32)?;
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }
}

pub(crate) struct L5Inject {
    rows: HashMap<usize, Vec<f32>>,
}

impl L5Inject {
    /// Returns `Some(L5Inject)` iff `INK_L5_INJECT_FILE` is set and readable.
    pub(crate) fn from_env() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("INK_L5_INJECT_FILE") else {
            return Ok(None);
        };
        if path.is_empty() {
            return Ok(None);
        }
        let mut f = File::open(&path)?;
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr)?;
        if &hdr[0..4] != b"L5I1" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid L5 inject magic in {}", Path::new(&path).display()),
            )
            .into());
        }
        let n_rows = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let hidden = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if hidden != E {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("L5 inject hidden={hidden}, expected {E}"),
            )
            .into());
        }
        let mut pos_bytes = vec![0u8; n_rows * 4];
        f.read_exact(&mut pos_bytes)?;
        let mut positions = Vec::with_capacity(n_rows);
        for chunk in pos_bytes.chunks_exact(4) {
            positions.push(u32::from_le_bytes(chunk.try_into().unwrap()) as usize);
        }
        let mut vec_bytes = vec![0u8; n_rows * E * 4];
        f.read_exact(&mut vec_bytes)?;
        let mut rows = HashMap::with_capacity(n_rows);
        for (i, pos) in positions.into_iter().enumerate() {
            let mut v = Vec::with_capacity(E);
            let base = i * E * 4;
            for c in vec_bytes[base..base + E * 4].chunks_exact(4) {
                v.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            rows.insert(pos, v);
        }
        Ok(Some(Self { rows }))
    }

    /// Overwrite `Arena::vec(out_vec)` at any token position present in the inject map.
    /// Must be called RIGHT AFTER `visit.slot == 5` completes (and after L5Tap if both active).
    pub(crate) fn apply_l5(
        &self,
        device: &mut Device,
        positions: Range<usize>,
        arenas: Range<usize>,
        arena_stride: u32,
        out_vec: usize,
    ) -> Result<()> {
        let rows = positions.len();
        if rows == 0 {
            return Ok(());
        }
        let stride = arena_stride as usize;
        let vec_off = Arena::vec(out_vec) as usize;
        let last = positions.end - 1;
        let base_arena = arenas.start;
        let stream = device.stream.clone();
        for pos in positions {
            let Some(vec) = self.rows.get(&pos) else {
                continue;
            };
            let phys_row = if rows == 1 { 0 } else { last - pos };
            let dst_start = base_arena + phys_row * stride + vec_off;
            stream
                .memcpy_htod(vec, &mut device.active_act_mut().slice_mut(dst_start..dst_start + E))?;
        }
        Ok(())
    }
}

fn write_l5_shard(
    path: &Path,
    seq_len: usize,
    use_f32: bool,
    h5_f16: &[u16],
    h5_f32: &[f32],
) -> Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(b"L5T1")?;
    w.write_all(&(seq_len as u32).to_le_bytes())?;
    w.write_all(&(E as u32).to_le_bytes())?;
    w.write_all(&(if use_f32 { 1u32 } else { 0u32 }).to_le_bytes())?;
    if use_f32 {
        for &v in h5_f32 {
            w.write_all(&v.to_le_bytes())?;
        }
    } else {
        for &bits in h5_f16 {
            w.write_all(&bits.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let rounded = mant + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((rounded >> 13) as u16)
}
