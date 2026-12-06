//! Local script and interactive frontend for the native multistream engine.
//!
//! One tick line drives one tick:
//!
//! ```text
//! {"inputs": [null, 41, "relay_lookup result"], "interrupt": false}
//! ```
//!
//! Each input entry is idle (`null`), a token id, or text. Text
//! becomes a per-channel queue consumed one token per tick, so queues on several
//! channels advance in parallel in channel order. A numeric id requires its
//! channel queue to be empty unless the line interrupts, which drops every
//! queued token first, so an input is never silently reordered behind text.
//!
//! Every tick writes one normalized `{tick, inputs, emitted, text_delta}` receipt
//! in the order of fixtures/PROTOCOL.md, plus the active rows and the occupied key
//! count. Prompts, errors and interactive echoes go to stderr, so stdout is a pure
//! receipt stream. `inputs` holds the ids actually presented to the engine, not
//! the strings that queued them.
//!
//! The frontend opens no listener, never executes or routes a channel's tool
//! output, and adds no role framing or end-of-message token: scripts carry their
//! own frame ids. Sampled emissions re-enter only through the engine's dense
//! output feedback; nothing here feeds an expected emission back as input.

use crate::multistream::{Multistream, TickReceipt};
use crate::{MultistreamGpuError, Result, Tokenizer};
use inkspren_core::MultistreamRun;
use inkspren_core::Opts;
use inkspren_core::multistream::tick::ChannelLayout;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::Path;

const MAX_LINE_BYTES: usize = 256 * 1024;
const INTERACTIVE_HELP: &str = "commands: /idle, /interrupt, /reset, /config, /help, /quit; a bare line queues on the first input; EOF quits";

/// The Linux tick runner. Everything shared with `serve` arrives in `options`; the arguments
/// are the ones only this command has.
pub(crate) fn run(args: MultistreamRun, options: &Opts) -> Result<()> {
    let interactive = args.tick_script.is_none() && io::stdin().is_terminal();
    let adapter = options.adapter.as_deref().map(|p| p.to_string_lossy().into_owned());
    let mut engine = Multistream::load_with_patches(
        &options.model,
        adapter.as_deref(),
        options.max_kv,
        args.device.unwrap_or(0),
        args.layout.as_deref().map(read_layout).transpose()?,
        args.scheduling.unwrap_or_default(),
        &options.patches,
        options.no_patch,
    )?;
    if args.webui || options.port_configured {
        let tk = engine.clone_tokenizer();
        let active_path = adapter.clone().unwrap_or_else(|| "base".to_string());
        let adapters = if let Some(ref p) = adapter {
            let discovered = inkspren_core::multistream::webui::discover_adapters(p);
            if discovered.is_empty() {
                vec![inkspren_core::multistream::webui::AdapterEntry {
                    name: Path::new(p)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("adapter")
                        .to_string(),
                    path: p.clone(),
                }]
            } else {
                discovered
            }
        } else {
            vec![inkspren_core::multistream::webui::AdapterEntry {
                name: "base".to_string(),
                path: "base".to_string(),
            }]
        };
        let seed = if options.seed == 0 {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64)
        } else {
            options.seed
        };
        inkspren_core::multistream::webui::run_server_with(
            &mut engine,
            tk,
            adapters,
            active_path,
            options.port,
            inkspren_core::multistream::tick::MsSamplerCfg::new(options.temp, options.top_k, options.top_p, options.silence_penalty, seed),
        );
        return Ok(());
    }
    if args.dump_daemon {
        return run_dump_daemon(&mut engine);
    }
    if let Some(ref dump_path) = args.dump_features {
        let script_path = args.tick_script.as_deref().ok_or_else(|| {
            MultistreamGpuError::InvalidChannelLayout {
                detail: "--dump-features requires --tick-script <episodes.jsonl>".into(),
            }
        })?;
        return run_dump_features(&mut engine, script_path, dump_path, options.max_ticks);
    }
    if let Some(ref cut_path) = args.dump_lora_cut {
        let script_path = args.tick_script.as_deref().ok_or_else(|| {
            MultistreamGpuError::InvalidChannelLayout {
                detail: "--dump-lora-cut requires --tick-script <episodes.jsonl>".into(),
            }
        })?;
        return run_dump_lora_cut(&mut engine, script_path, cut_path, options.max_ticks);
    }
    if let Some(ref coda_path) = args.dump_coda_cut {
        let script_path = args.tick_script.as_deref().ok_or_else(|| {
            MultistreamGpuError::InvalidChannelLayout {
                detail: "--dump-coda-cut requires --tick-script <episodes.jsonl>".into(),
            }
        })?;
        return run_dump_state_cut(
            &mut engine,
            script_path,
            coda_path,
            options.max_ticks,
            crate::schedule::MsTickMode::CodaCut,
        );
    }
    if let Some(ref loop2_path) = args.dump_loop2_cut {
        let script_path = args.tick_script.as_deref().ok_or_else(|| {
            MultistreamGpuError::InvalidChannelLayout {
                detail: "--dump-loop2-cut requires --tick-script <episodes.jsonl>".into(),
            }
        })?;
        return run_dump_state_cut(
            &mut engine,
            script_path,
            loop2_path,
            options.max_ticks,
            crate::schedule::MsTickMode::Loop2Cut,
        );
    }
    let mut driver = Driver::new(engine, options.max_ticks);
    let input: Box<dyn BufRead> = match &args.tick_script {
        Some(path) if path.as_os_str() != "-" => Box::new(BufReader::new(open(path)?)),
        _ => Box::new(io::stdin().lock()),
    };
    let stdout = io::stdout();
    let mut out = stdout.lock();
    if interactive {
        run_interactive(&mut driver, input, &mut out)
    } else {
        run_script(&mut driver, input, &mut out)
    }
}

fn read_layout(path: &Path) -> Result<ChannelLayout> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_LINE_BYTES {
        return Err(MultistreamGpuError::LayoutFileTooLarge {
            max_bytes: MAX_LINE_BYTES,
        }
        .into());
    }
    ChannelLayout::from_json(&serde_json::from_slice(&bytes)?).map_err(|detail| {
        MultistreamGpuError::InvalidChannelLayout {
            detail: detail.into(),
        }
        .into()
    })
}

fn open(path: &Path) -> Result<File> {
    File::open(path).map_err(|source| {
        MultistreamGpuError::ScriptOpenFailed {
            path: path.display().to_string().into(),
            source,
        }
        .into()
    })
}

/// Teacher-forced episode runner that dumps exact pre-head `f32[E]` hidden vectors for every
/// supervised output row into a binary `.msfeat` shard (`MSFT0001`).
fn run_dump_features(
    engine: &mut Multistream,
    script_path: &Path,
    out_path: &Path,
    max_ticks_opt: Option<u32>,
) -> Result<()> {
    use std::io::{BufWriter, Seek, SeekFrom};
    use std::time::Instant;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = open(script_path)?;
    let reader = BufReader::new(file);
    let out_file = File::create(out_path)?;
    let mut out = BufWriter::with_capacity(4 * 1024 * 1024, out_file);

    let hidden_dim: u32 = crate::model::E as u32;
    out.write_all(b"MSFT0001")?;
    out.write_all(&hidden_dim.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?; // placeholder for n_rows

    let output_channels: Vec<u8> = engine.layout().outputs().iter().map(|&c| c as u8).collect();
    let n_in = engine.layout().inputs().len();
    let n_out = output_channels.len();
    let sil = engine.report_config()["silence_id"].as_u64().unwrap_or(200007) as u32;
    let max_kv = engine.report_config()["max_kv"].as_u64().unwrap_or(8192) as usize;

    let t0 = Instant::now();
    let mut total_rows: u32 = 0;
    let mut total_ticks: u64 = 0;
    let mut ep_count: u32 = 0;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ep: Value = serde_json::from_str(trimmed).map_err(|source| {
            MultistreamGpuError::ScriptLineInvalidJson {
                line: line_idx + 1,
                source,
            }
        })?;
        let ep_id = ep.get("id").and_then(Value::as_str).unwrap_or("episode");
        let ticks = ep
            .get("ticks")
            .and_then(Value::as_array)
            .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                line: line_idx + 1,
                field: "ticks",
            })?;

        if ep_count > 0 {
            engine.reset()?;
        }
        let mut ep_rows: u32 = 0;
        let mut ep_ticks: u32 = 0;
        let tick_limit = max_ticks_opt.map_or(ticks.len(), |m| ticks.len().min(m as usize));

        let chunk_ticks_cap: usize = std::env::var("INK_MS_CHUNK_TICKS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
            .clamp(1, 36);
        let max_rows_per_chunk: usize = 240;
        let max_row_per_tick = n_in + n_out;
        let mut cur_kv: usize = 0;

        let mut t_idx = 0usize;
        while t_idx < tick_limit {
            let mut chunk_io: Vec<(Vec<Option<u32>>, Vec<u32>)> = Vec::new();
            let mut chunk_sup: Vec<Vec<bool>> = Vec::new();
            let mut est_rows = 0usize;
            let mut est_kv = cur_kv;
            while t_idx < tick_limit
                && chunk_io.len() < chunk_ticks_cap
                && est_rows + max_row_per_tick <= max_rows_per_chunk
                && est_kv + max_row_per_tick < max_kv
            {
                let tick_val = &ticks[t_idx];
                let in_arr = tick_val
                    .get("inputs")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "inputs",
                    })?;
                let teach_arr = tick_val
                    .get("teacher")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "teacher",
                    })?;
                let sup_arr = tick_val
                    .get("supervised")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "supervised",
                    })?;
                if in_arr.len() != n_in || teach_arr.len() != n_out || sup_arr.len() != n_out {
                    return Err(MultistreamGpuError::TickAxisMismatch.into());
                }
                let inputs: Vec<Option<u32>> = in_arr
                    .iter()
                    .map(|v| {
                        if v.is_null() {
                            None
                        } else {
                            v.as_u64().map(|x| x as u32)
                        }
                    })
                    .collect();
                let teacher: Vec<u32> = teach_arr
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(sil as u64) as u32)
                    .collect();
                let supervised: Vec<bool> = sup_arr
                    .iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect();
                est_rows += inputs.iter().filter(|x| x.is_some()).count() + n_out;
                est_kv += max_row_per_tick;
                chunk_io.push((inputs, teacher));
                chunk_sup.push(supervised);
                t_idx += 1;
            }
            if chunk_io.is_empty() {
                break;
            }
            let results = if chunk_io.len() == 1 {
                match engine.step_teacher_hidden(&chunk_io[0].0, &chunk_io[0].1) {
                    Ok(pair) => vec![pair],
                    Err(err) => {
                        eprintln!(
                            "[ms_tap] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            } else {
                match engine.step_chunk_hidden(&chunk_io) {
                    Ok(pairs) => pairs,
                    Err(err) => {
                        eprintln!(
                            "[ms_tap] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            };
            for (((_, teacher), supervised), (receipt, hiddens)) in
                chunk_io.iter().zip(chunk_sup.iter()).zip(results.iter())
            {
                ep_ticks += 1;
                total_ticks += 1;
                cur_kv = receipt.n_kv;
                for slot in 0..n_out {
                    if !supervised[slot] {
                        continue;
                    }
                    let h = &hiddens[slot];
                    out.write_all(&ep_count.to_le_bytes())?;
                    out.write_all(&receipt.tick.to_le_bytes())?;
                    out.write_all(&[output_channels[slot], slot as u8, 0, 0])?;
                    out.write_all(&teacher[slot].to_le_bytes())?;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            h.as_ptr() as *const u8,
                            h.len() * size_of::<f32>(),
                        )
                    };
                    out.write_all(bytes)?;
                    total_rows += 1;
                    ep_rows += 1;
                }
            }
            if cur_kv + max_row_per_tick >= max_kv {
                eprintln!(
                    "[ms_tap] reached KV cap ({}/{}) on {ep_id} at tick {t_idx}",
                    cur_kv, max_kv
                );
                break;
            }
        }
        ep_count += 1;
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        eprintln!(
            "[ms_tap] ep={ep_count} id={ep_id} ticks={ep_ticks} rows={ep_rows} total_rows={total_rows} speed={:.1} ticks/s",
            total_ticks as f64 / secs
        );
    }

    out.flush()?;
    let mut inner = out.into_inner().map_err(|e| e.into_error())?;
    inner.seek(SeekFrom::Start(12))?;
    inner.write_all(&total_rows.to_le_bytes())?;
    inner.flush()?;
    eprintln!(
        "[ms_tap] DONE: {ep_count} episodes, {total_ticks} ticks, {total_rows} supervised rows -> {} ({:.2}s)",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Teacher-forced episode runner that dumps compact FP16 Layer-23 pre-`wo` cut shards (`.mscut`,
/// magic `MSCT0001`) for Stage 2 joint Layer-23 backbone LoRA + readout training on GPU 0.
fn run_dump_lora_cut(
    engine: &mut Multistream,
    script_path: &Path,
    out_path: &Path,
    max_ticks_opt: Option<u32>,
) -> Result<()> {
    use std::io::{BufWriter, Seek, SeekFrom};
    use std::time::Instant;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = open(script_path)?;
    let reader = BufReader::new(file);
    let out_file = File::create(out_path)?;
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    // Header (24 bytes): MSCT0001 | layer(u32) | n_bank(u32) | n_episodes(u32) | n_rows(u32)
    out.write_all(b"MSCT0001")?;
    out.write_all(&23u32.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?; // patched with observed n_bank
    out.write_all(&0u32.to_le_bytes())?; // patched with ep_count
    out.write_all(&0u32.to_le_bytes())?; // patched with total_rows

    let n_in = engine.layout().inputs().len();
    let n_out = engine.layout().outputs().len();
    let out_ch_to_slot: std::collections::HashMap<usize, u8> = engine
        .layout()
        .outputs()
        .iter()
        .enumerate()
        .map(|(slot, &ch)| (ch, slot as u8))
        .collect();
    let sil = engine.report_config()["silence_id"].as_u64().unwrap_or(200007) as u32;
    let max_kv = engine.report_config()["max_kv"].as_u64().unwrap_or(8192) as usize;

    let f32_to_f16_bits = |v: f32| -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (1 - new_exp);
            return sign | ((m + 0x1000) >> 13) as u16;
        }
        let rounded = mant + 0x1000;
        if (rounded & 0x0080_0000) != 0 {
            sign | (((new_exp + 1) as u16) << 10)
        } else {
            sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
        }
    };

    let mut f16_buf: Vec<u16> = Vec::with_capacity(3072 + 2304 * 8);
    let write_f16_slice = |out: &mut BufWriter<File>, vals: &[f32], buf: &mut Vec<u16>| -> io::Result<()> {
        buf.clear();
        buf.extend(vals.iter().map(|&v| f32_to_f16_bits(v)));
        let bytes = unsafe {
            std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * size_of::<u16>())
        };
        out.write_all(bytes)
    };

    let t0 = Instant::now();
    let mut total_rows: u32 = 0;
    let mut total_ticks: u64 = 0;
    let mut ep_count: u32 = 0;
    let mut observed_n_bank: u32 = 0;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ep: Value = serde_json::from_str(trimmed).map_err(|source| {
            MultistreamGpuError::ScriptLineInvalidJson {
                line: line_idx + 1,
                source,
            }
        })?;
        let ep_id = ep.get("id").and_then(Value::as_str).unwrap_or("episode");
        let ticks = ep
            .get("ticks")
            .and_then(Value::as_array)
            .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                line: line_idx + 1,
                field: "ticks",
            })?;

        if ep_count > 0 {
            engine.reset()?;
        }
        let mut ep_rows: u32 = 0;
        let mut ep_ticks: u32 = 0;
        let tick_limit = max_ticks_opt.map_or(ticks.len(), |m| ticks.len().min(m as usize));

        let chunk_ticks_cap: usize = std::env::var("INK_MS_CHUNK_TICKS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
            .clamp(1, 36);
        let max_rows_per_chunk: usize = 240;
        let max_row_per_tick = n_in + n_out;
        let mut cur_kv: usize = 0;

        let mut t_idx = 0usize;
        while t_idx < tick_limit {
            let mut chunk_io: Vec<(Vec<Option<u32>>, Vec<u32>)> = Vec::new();
            let mut chunk_sup: Vec<Vec<bool>> = Vec::new();
            let mut est_rows = 0usize;
            let mut est_kv = cur_kv;
            while t_idx < tick_limit
                && chunk_io.len() < chunk_ticks_cap
                && est_rows + max_row_per_tick <= max_rows_per_chunk
                && est_kv + max_row_per_tick < max_kv
            {
                let tick_val = &ticks[t_idx];
                let in_arr = tick_val
                    .get("inputs")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "inputs",
                    })?;
                let teach_arr = tick_val
                    .get("teacher")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "teacher",
                    })?;
                let sup_arr = tick_val
                    .get("supervised")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "supervised",
                    })?;
                if in_arr.len() != n_in || teach_arr.len() != n_out || sup_arr.len() != n_out {
                    return Err(MultistreamGpuError::TickAxisMismatch.into());
                }
                let inputs: Vec<Option<u32>> = in_arr
                    .iter()
                    .map(|v| if v.is_null() { None } else { v.as_u64().map(|x| x as u32) })
                    .collect();
                let teacher: Vec<u32> = teach_arr
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(sil as u64) as u32)
                    .collect();
                let supervised: Vec<bool> = sup_arr
                    .iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect();
                est_rows += inputs.iter().filter(|x| x.is_some()).count() + n_out;
                est_kv += max_row_per_tick;
                chunk_io.push((inputs, teacher));
                chunk_sup.push(supervised);
                t_idx += 1;
            }
            if chunk_io.is_empty() {
                break;
            }
            let results = if chunk_io.len() == 1 {
                match engine.step_teacher_l23_cut(&chunk_io[0].0, &chunk_io[0].1) {
                    Ok(pair) => vec![pair],
                    Err(err) => {
                        eprintln!(
                            "[ms_cut] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            } else {
                match engine.step_chunk_l23_cut(&chunk_io) {
                    Ok(pairs) => pairs,
                    Err(err) => {
                        eprintln!(
                            "[ms_cut] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            };
            for (((_, teacher), supervised), (receipt, cuts)) in
                chunk_io.iter().zip(chunk_sup.iter()).zip(results.iter())
            {
                ep_ticks += 1;
                total_ticks += 1;
                cur_kv = receipt.n_kv;
                for (row_meta, cut) in receipt.rows.iter().zip(cuts.iter()) {
                    let n_bank = cut.bank.len() as u32;
                    if observed_n_bank == 0 {
                        observed_n_bank = n_bank;
                    }
                    let slot = out_ch_to_slot.get(&row_meta.channel).copied().unwrap_or(255u8);
                    let is_sup = if slot != 255 && supervised[slot as usize] { 1u8 } else { 0u8 };
                    let tgt = if slot != 255 { teacher[slot as usize] } else { sil };
                    out.write_all(&ep_count.to_le_bytes())?;
                    out.write_all(&receipt.tick.to_le_bytes())?;
                    out.write_all(&[row_meta.channel as u8, slot, is_sup, 0u8])?;
                    out.write_all(&tgt.to_le_bytes())?;
                    out.write_all(&n_bank.to_le_bytes())?;
                    out.write_all(&0u32.to_le_bytes())?;
                    write_f16_slice(&mut out, &cut.input_wo, &mut f16_buf)?;
                    write_f16_slice(&mut out, &cut.raw_wo, &mut f16_buf)?;
                    write_f16_slice(&mut out, &cut.attention_residual, &mut f16_buf)?;
                    for b in &cut.bank {
                        write_f16_slice(&mut out, b, &mut f16_buf)?;
                    }
                    total_rows += 1;
                    ep_rows += 1;
                }
            }
            if cur_kv + max_row_per_tick >= max_kv {
                break;
            }
        }
        ep_count += 1;
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        eprintln!(
            "[ms_cut] ep={ep_count} id={ep_id} ticks={ep_ticks} rows={ep_rows} total_rows={total_rows} speed={:.1} ticks/s",
            total_ticks as f64 / secs
        );
    }

    out.flush()?;
    let mut inner = out.into_inner().map_err(|e| e.into_error())?;
    inner.seek(SeekFrom::Start(12))?;
    inner.write_all(&observed_n_bank.to_le_bytes())?;
    inner.write_all(&ep_count.to_le_bytes())?;
    inner.write_all(&total_rows.to_le_bytes())?;
    inner.flush()?;
    eprintln!(
        "[ms_cut] DONE: {ep_count} episodes, {total_ticks} ticks, {total_rows} active rows (n_bank={observed_n_bank}) -> {} ({:.2}s)",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Teacher-forced episode runner that dumps BF16 intermediate backbone state shards (`.msck`,
/// magic `MSCK0001`) at either `CodaCut` (pre-L18 post-LoopCD, 4 vecs/row) or `Loop2Cut`
/// (pre-L6 Loop Pass 2, 6 vecs/row), together with exact per-episode causal `EpisodeRows`
/// metadata so PyTorch can backprop through the remaining 6 or 18 layers directly.
fn run_dump_state_cut(
    engine: &mut Multistream,
    script_path: &Path,
    out_path: &Path,
    max_ticks_opt: Option<u32>,
    cut_mode: crate::schedule::MsTickMode,
) -> Result<()> {
    use crate::schedule::MsTickMode;
    use std::io::{BufWriter, Seek, SeekFrom};
    use std::time::Instant;

    let (cut_kind, expected_vecs, tag): (u32, u32, &str) = match cut_mode {
        MsTickMode::CodaCut => (0, 4, "coda"),
        MsTickMode::Loop2Cut => (1, 6, "loop2"),
        _ => unreachable!("run_dump_state_cut only supports CodaCut or Loop2Cut"),
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = open(script_path)?;
    let reader = BufReader::new(file);
    let out_file = File::create(out_path)?;
    let mut out = BufWriter::with_capacity(8 * 1024 * 1024, out_file);

    // Header (24 bytes): MSCK0001 | cut_kind(u32) | n_vecs(u32) | n_episodes(u32) | total_rows(u32)
    out.write_all(b"MSCK0001")?;
    out.write_all(&cut_kind.to_le_bytes())?;
    out.write_all(&expected_vecs.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?; // patched with ep_count
    out.write_all(&0u32.to_le_bytes())?; // patched with total_rows

    let n_channels = engine.layout().channels().len();
    let n_in = engine.layout().inputs().len();
    let n_out = engine.layout().outputs().len();
    let out_ch_to_slot: std::collections::HashMap<usize, u8> = engine
        .layout()
        .outputs()
        .iter()
        .enumerate()
        .map(|(slot, &ch)| (ch, slot as u8))
        .collect();
    let sil = engine.report_config()["silence_id"].as_u64().unwrap_or(200007) as u32;
    let max_kv = engine.report_config()["max_kv"].as_u64().unwrap_or(8192) as usize;

    let f32_to_bf16_bits = |v: f32| -> u16 {
        let bits = v.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
        (bits.wrapping_add(rounding) >> 16) as u16
    };

    let t0 = Instant::now();
    let mut total_rows: u32 = 0;
    let mut total_ticks: u64 = 0;
    let mut ep_count: u32 = 0;

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ep: Value = serde_json::from_str(trimmed).map_err(|source| {
            MultistreamGpuError::ScriptLineInvalidJson {
                line: line_idx + 1,
                source,
            }
        })?;
        let ep_id = ep.get("id").and_then(Value::as_str).unwrap_or("episode");
        let ticks = ep
            .get("ticks")
            .and_then(Value::as_array)
            .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                line: line_idx + 1,
                field: "ticks",
            })?;

        if ep_count > 0 {
            engine.reset()?;
        }

        let tick_limit = max_ticks_opt.map_or(ticks.len(), |m| ticks.len().min(m as usize));
        let chunk_ticks_cap: usize = std::env::var("INK_MS_CHUNK_TICKS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(32)
            .clamp(1, 36);
        let max_rows_per_chunk: usize = 240;
        let max_row_per_tick = n_in + n_out;
        let mut cur_kv: usize = 0;

        let mut ep_ticks_count: u32 = 0;
        let mut row_ticks: Vec<u32> = Vec::new();
        let mut row_keys: Vec<u32> = Vec::new();
        let mut row_prev: Vec<[u32; 3]> = Vec::new();
        let mut row_past: Vec<u32> = Vec::new();
        let mut row_channels: Vec<u8> = Vec::new();
        let mut sup_idx: Vec<u32> = Vec::new();
        let mut sup_slots: Vec<u8> = Vec::new();
        let mut sup_targets: Vec<u32> = Vec::new();
        let mut state_bf16: Vec<u16> = Vec::new();
        let mut conv_hist: Vec<Vec<u32>> = vec![Vec::new(); n_channels];

        let mut t_idx = 0usize;
        while t_idx < tick_limit {
            let mut chunk_io: Vec<(Vec<Option<u32>>, Vec<u32>)> = Vec::new();
            let mut chunk_sup: Vec<Vec<bool>> = Vec::new();
            let mut est_rows = 0usize;
            let mut est_kv = cur_kv;
            while t_idx < tick_limit
                && chunk_io.len() < chunk_ticks_cap
                && est_rows + max_row_per_tick <= max_rows_per_chunk
                && est_kv + max_row_per_tick < max_kv
            {
                let tick_val = &ticks[t_idx];
                let in_arr = tick_val
                    .get("inputs")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "inputs",
                    })?;
                let teach_arr = tick_val
                    .get("teacher")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "teacher",
                    })?;
                let sup_arr = tick_val
                    .get("supervised")
                    .and_then(Value::as_array)
                    .ok_or(MultistreamGpuError::ScriptLineInvalidField {
                        line: line_idx + 1,
                        field: "supervised",
                    })?;
                if in_arr.len() != n_in || teach_arr.len() != n_out || sup_arr.len() != n_out {
                    return Err(MultistreamGpuError::TickAxisMismatch.into());
                }
                let inputs: Vec<Option<u32>> = in_arr
                    .iter()
                    .map(|v| if v.is_null() { None } else { v.as_u64().map(|x| x as u32) })
                    .collect();
                let teacher: Vec<u32> = teach_arr
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(sil as u64) as u32)
                    .collect();
                let supervised: Vec<bool> = sup_arr
                    .iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect();
                est_rows += inputs.iter().filter(|x| x.is_some()).count() + n_out;
                est_kv += max_row_per_tick;
                chunk_io.push((inputs, teacher));
                chunk_sup.push(supervised);
                t_idx += 1;
            }
            if chunk_io.is_empty() {
                break;
            }
            let results = if chunk_io.len() == 1 {
                match engine.step_teacher_state_cut(&chunk_io[0].0, &chunk_io[0].1, cut_mode) {
                    Ok(pair) => vec![pair],
                    Err(err) => {
                        eprintln!(
                            "[ms_{tag}] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            } else {
                match engine.step_chunk_state_cut(&chunk_io, cut_mode) {
                    Ok(pairs) => pairs,
                    Err(err) => {
                        eprintln!(
                            "[ms_{tag}] stopping episode {ep_id} at tick {t_idx} (max_kv={max_kv}): {err}"
                        );
                        engine.reset()?;
                        break;
                    }
                }
            };
            for (((_, teacher), supervised), (receipt, cuts)) in
                chunk_io.iter().zip(chunk_sup.iter()).zip(results.iter())
            {
                ep_ticks_count += 1;
                total_ticks += 1;
                let n_past = row_keys.len() as u32;
                cur_kv = receipt.n_kv;
                for (row_meta, cut) in receipt.rows.iter().zip(cuts.iter()) {
                    let r_idx = row_ticks.len() as u32;
                    let ch = row_meta.channel;
                    row_ticks.push(receipt.tick);
                    row_past.push(n_past);
                    row_channels.push(ch as u8);
                    let hist = &mut conv_hist[ch];
                    let hlen = hist.len();
                    let p0 = if hlen >= 3 { hist[hlen - 3] } else { u32::MAX };
                    let p1 = if hlen >= 2 { hist[hlen - 2] } else { u32::MAX };
                    let p2 = if hlen >= 1 { hist[hlen - 1] } else { u32::MAX };
                    row_prev.push([p0, p1, p2]);
                    hist.push(r_idx);
                    if row_meta.key.is_some() {
                        row_keys.push(r_idx);
                    }
                    if let Some(&slot) = out_ch_to_slot.get(&ch) {
                        if supervised[slot as usize] {
                            sup_idx.push(r_idx);
                            sup_slots.push(slot);
                            sup_targets.push(teacher[slot as usize]);
                        }
                    }
                    for v in &cut.vecs {
                        state_bf16.extend(v.iter().map(|&x| f32_to_bf16_bits(x)));
                    }
                }
            }
            if cur_kv + max_row_per_tick >= max_kv {
                break;
            }
        }

        if sup_idx.is_empty() {
            continue;
        }
        let n_rows = row_ticks.len() as u32;
        for lag in &mut row_prev {
            for idx in lag.iter_mut() {
                if *idx == u32::MAX {
                    *idx = n_rows;
                }
            }
        }

        let id_bytes = ep_id.as_bytes();
        out.write_all(&(id_bytes.len() as u32).to_le_bytes())?;
        out.write_all(id_bytes)?;
        out.write_all(&ep_ticks_count.to_le_bytes())?;
        out.write_all(&n_rows.to_le_bytes())?;
        out.write_all(&(row_keys.len() as u32).to_le_bytes())?;
        out.write_all(&(sup_idx.len() as u32).to_le_bytes())?;

        let write_u32_slice = |out: &mut BufWriter<File>, s: &[u32]| -> io::Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * size_of::<u32>())
            };
            out.write_all(bytes)
        };
        write_u32_slice(&mut out, &row_ticks)?;
        write_u32_slice(&mut out, &row_keys)?;
        let prev_flat: Vec<u32> = row_prev.iter().flat_map(|a| a.iter().copied()).collect();
        write_u32_slice(&mut out, &prev_flat)?;
        write_u32_slice(&mut out, &row_past)?;
        out.write_all(&row_channels)?;
        write_u32_slice(&mut out, &sup_idx)?;
        out.write_all(&sup_slots)?;
        write_u32_slice(&mut out, &sup_targets)?;
        let bf16_bytes = unsafe {
            std::slice::from_raw_parts(
                state_bf16.as_ptr() as *const u8,
                state_bf16.len() * size_of::<u16>(),
            )
        };
        out.write_all(bf16_bytes)?;

        total_rows += n_rows;
        ep_count += 1;
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        eprintln!(
            "[ms_{tag}] ep={ep_count} id={ep_id} ticks={ep_ticks_count} rows={n_rows} keys={} sup={} speed={:.1} ticks/s",
            row_keys.len(),
            sup_idx.len(),
            total_ticks as f64 / secs
        );
    }

    out.flush()?;
    let mut inner = out.into_inner().map_err(|e| e.into_error())?;
    inner.seek(SeekFrom::Start(16))?;
    inner.write_all(&ep_count.to_le_bytes())?;
    inner.write_all(&total_rows.to_le_bytes())?;
    inner.flush()?;
    eprintln!(
        "[ms_{tag}] DONE: {ep_count} episodes, {total_ticks} ticks, {total_rows} rows (vecs={expected_vecs}) -> {} ({:.2}s)",
        out_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Persistent resident daemon: loads the IQ3 model ONCE on GPU 1 and services JSONL
/// `dump_features`, `dump_lora_cut`, `swap_adapter`, and `quit` commands on stdin/stdout
/// with zero model reloads between passes or shards.
fn run_dump_daemon(engine: &mut Multistream) -> Result<()> {
    use inkspren_core::multistream::webui::MultistreamBackend;

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    writeln!(out, "{}", json!({"ready": true}))?;
    out.flush()?;

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                writeln!(out, "{}", json!({"ok": false, "error": e.to_string()}))?;
                out.flush()?;
                continue;
            }
        };
        let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
        match cmd {
            "quit" => {
                writeln!(out, "{}", json!({"ok": true, "quit": true}))?;
                out.flush()?;
                break;
            }
            "swap_adapter" => {
                let path = req.get("path").and_then(Value::as_str).unwrap_or("");
                match engine.swap_adapter(path) {
                    Ok(()) => writeln!(out, "{}", json!({"ok": true, "adapter": path}))?,
                    Err(e) => writeln!(out, "{}", json!({"ok": false, "error": e}))?,
                }
                out.flush()?;
            }
            "dump_features" | "dump_lora_cut" | "dump_coda_cut" | "dump_loop2_cut" => {
                let script = req.get("script").and_then(Value::as_str).unwrap_or("");
                let dst = req.get("out").and_then(Value::as_str).unwrap_or("");
                let max_ticks = req
                    .get("max_ticks")
                    .and_then(Value::as_u64)
                    .filter(|&v| v > 0)
                    .map(|v| v as u32);
                engine.reset()?;
                let res = match cmd {
                    "dump_features" => {
                        run_dump_features(engine, Path::new(script), Path::new(dst), max_ticks)
                    }
                    "dump_lora_cut" => {
                        run_dump_lora_cut(engine, Path::new(script), Path::new(dst), max_ticks)
                    }
                    "dump_coda_cut" => run_dump_state_cut(
                        engine,
                        Path::new(script),
                        Path::new(dst),
                        max_ticks,
                        crate::schedule::MsTickMode::CodaCut,
                    ),
                    "dump_loop2_cut" => run_dump_state_cut(
                        engine,
                        Path::new(script),
                        Path::new(dst),
                        max_ticks,
                        crate::schedule::MsTickMode::Loop2Cut,
                    ),
                    _ => unreachable!(),
                };
                match res {
                    Ok(()) => writeln!(out, "{}", json!({"ok": true, "out": dst}))?,
                    Err(e) => writeln!(out, "{}", json!({"ok": false, "error": e.to_string()}))?,
                }
                out.flush()?;
            }
            other => {
                writeln!(out, "{}", json!({"ok": false, "error": format!("unknown cmd {other:?}")}))?;
                out.flush()?;
            }
        }
    }
    Ok(())
}




/// One script line: one entry per input channel plus an optional queue interrupt.
#[derive(Debug, PartialEq)]
struct TickLine {
    inputs: Vec<Entry>,
    interrupt: bool,
}

impl TickLine {
    fn idle(inputs: usize) -> Self {
        Self {
            inputs: (0..inputs).map(|_| Entry::Idle).collect(),
            interrupt: false,
        }
    }
}

#[derive(Debug, Default, PartialEq)]
enum Entry {
    #[default]
    Idle,
    Id(u32),
    Text(String),
}

fn parse_line(line: &str, line_no: usize, vocab: Option<u32>, input_count: usize) -> Result<TickLine> {
    let mut object = match serde_json::from_str::<Value>(line) {
        Ok(Value::Object(object)) => object,
        Ok(_) => return Err(MultistreamGpuError::ScriptLineNotObject { line: line_no }.into()),
        Err(source) => {
            return Err(MultistreamGpuError::ScriptLineInvalidJson {
                line: line_no,
                source,
            }
            .into());
        }
    };
    let inputs = object.remove("inputs").ok_or(MultistreamGpuError::ScriptLineInvalidField {
        line: line_no,
        field: "inputs",
    })?;
    let interrupt = match object.remove("interrupt") {
        None => false,
        Some(Value::Bool(flag)) => flag,
        Some(_) => {
            return Err(MultistreamGpuError::ScriptLineInvalidField {
                line: line_no,
                field: "interrupt",
            }
            .into());
        }
    };
    if let Some((key, _)) = object.into_iter().next() {
        return Err(MultistreamGpuError::ScriptLineUnknownKey {
            line: line_no,
            key: key.into(),
        }
        .into());
    }
    let Value::Array(entries) = inputs else {
        return Err(MultistreamGpuError::ScriptLineInvalidField {
            line: line_no,
            field: "inputs",
        }
        .into());
    };
    if entries.len() != input_count {
        return Err(MultistreamGpuError::ScriptInputsLengthMismatch {
            line: line_no,
            expected: input_count,
            got: entries.len(),
        }
        .into());
    }
    let parsed = entries
        .into_iter()
        .enumerate()
        .map(|(channel, entry)| parse_entry(entry, channel, line_no, vocab))
        .collect::<Result<_>>()?;
    Ok(TickLine {
        inputs: parsed,
        interrupt,
    })
}

fn parse_entry(entry: Value, channel: usize, line_no: usize, vocab: Option<u32>) -> Result<Entry> {
    match entry {
        Value::Null => Ok(Entry::Idle),
        Value::Number(number) => {
            let id = number
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or(MultistreamGpuError::ScriptChannelInvalidEntry {
                    line: line_no,
                    channel,
                })?;
            if let Some(vocab) = vocab {
                if id >= vocab {
                    return Err(MultistreamGpuError::ScriptChannelTokenOutOfVocab {
                        line: line_no,
                        channel,
                        id,
                        vocab,
                    }
                    .into());
                }
            }
            Ok(Entry::Id(id))
        }
        Value::String(text) if text.is_empty() => Err(MultistreamGpuError::ScriptChannelEmptyText {
            line: line_no,
            channel,
        }
        .into()),
        Value::String(text) => Ok(Entry::Text(text)),
        _ => Err(MultistreamGpuError::ScriptChannelInvalidEntry {
            line: line_no,
            channel,
        }
        .into()),
    }
}

/// Resolve one line against the channel queues, one token per channel per tick.
fn resolve(
    queues: &mut [VecDeque<u32>],
    line: TickLine,
    encode: impl Fn(&str) -> Vec<u32>,
) -> Result<Vec<Option<u32>>> {
    if line.interrupt {
        for queue in queues.iter_mut() {
            queue.clear();
        }
    }
    let mut inputs = vec![None; queues.len()];
    for (channel, entry) in line.inputs.into_iter().enumerate() {
        match entry {
            Entry::Idle => {}
            Entry::Id(id) => {
                if !queues[channel].is_empty() {
                    return Err(MultistreamGpuError::ChannelQueueBlocked {
                        channel,
                        id,
                        pending: queues[channel].len(),
                    }
                    .into());
                }
                inputs[channel] = Some(id);
            }
            Entry::Text(text) => {
                let tokens = encode(&text);
                if tokens.is_empty() {
                    return Err(MultistreamGpuError::ChannelEmptyEncoding { channel }.into());
                }
                queues[channel].extend(tokens);
            }
        }
    }
    for (channel, input) in inputs.iter_mut().enumerate() {
        if input.is_none() {
            *input = queues[channel].pop_front();
        }
    }
    Ok(inputs)
}

/// Control ids the adapter reports, so a control token never contributes text
/// even where the tokenizer does not flag it special.
#[derive(Debug, Default, Clone, Copy)]
struct Control {
    silence: Option<u32>,
    eom: Option<u32>,
}

impl Control {
    fn is_control(self, tokenizer: &Tokenizer, id: u32) -> bool {
        tokenizer.is_special(id) || self.silence == Some(id) || self.eom == Some(id)
    }
}

/// Incremental raw text of the output channels. A multi-byte character
/// split across ticks stays pending until it decodes, and a control token emits
/// no text without dropping a pending fragment.
#[derive(Default)]
struct TextStream {
    pending: Vec<Vec<u8>>,
}

impl TextStream {
    fn observe(&mut self, emitted: &[u32], tokenizer: &Tokenizer, control: Control) -> Vec<String> {
        let mut deltas = Vec::with_capacity(emitted.len());
        for (channel, &id) in emitted.iter().enumerate() {
            let pending = &mut self.pending[channel];
            if !control.is_control(tokenizer, id) {
                pending.extend_from_slice(tokenizer.decode_bytes(id));
            }
            deltas.push(take_text(pending));
        }
        deltas
    }

    fn clear(&mut self) {
        for pending in &mut self.pending {
            pending.clear();
        }
    }
}

/// Take the decodable prefix of `pending`, replacing bytes that can never
/// complete a character.
fn take_text(pending: &mut Vec<u8>) -> String {
    let mut text = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(whole) => {
                text.push_str(whole);
                pending.clear();
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                text.push_str(std::str::from_utf8(&pending[..valid]).expect("valid prefix"));
                match error.error_len() {
                    Some(invalid) => {
                        text.push('\u{FFFD}');
                        pending.drain(..valid + invalid);
                    }
                    None => {
                        pending.drain(..valid);
                        break;
                    }
                }
            }
        }
    }
    text
}

/// What the interactive echo shows for the last finished tick.
struct Echo {
    emitted: Vec<u32>,
    text: Vec<String>,
}

struct Driver {
    engine: Multistream,
    queues: Vec<VecDeque<u32>>,
    text: TextStream,
    last: Option<Echo>,
    ticks: u32,
    n_kv: usize,
    max_ticks: Option<u32>,
    vocab: Option<u32>,
    control: Control,
}

impl Driver {
    fn new(engine: Multistream, max_ticks: Option<u32>) -> Self {
        let config = engine.report_config();
        let id = |key: &str| {
            config
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
        };
        let vocab = id("n_vocab");
        let control = Control {
            silence: id("silence_id"),
            eom: id("eom_id"),
        };
        let queues = vec![VecDeque::new(); engine.layout().inputs().len()];
        let text = TextStream {
            pending: vec![Vec::new(); engine.layout().outputs().len()],
        };
        Self {
            engine,
            queues,
            text,
            last: None,
            ticks: 0,
            n_kv: 0,
            max_ticks,
            vocab,
            control,
        }
    }

    fn step(&mut self, line: TickLine, out: &mut impl Write) -> Result<()> {
        let engine = &self.engine;
        let inputs = resolve(&mut self.queues, line, |text| {
            engine.tokenizer().encode(text, false)
        })?;
        let receipt = self.engine.step(&inputs)?;
        let deltas = self
            .text
            .observe(&receipt.emitted, self.engine.tokenizer(), self.control);
        let value = receipt_json(&receipt, &inputs, &deltas);
        serde_json::to_writer(&mut *out, &value)?;
        out.write_all(b"\n")?;
        out.flush()?;
        self.ticks += 1;
        self.n_kv = receipt.n_kv;
        self.last = Some(Echo {
            emitted: receipt.emitted,
            text: deltas,
        });
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.engine.reset()?;
        for queue in self.queues.iter_mut() {
            queue.clear();
        }
        self.text.clear();
        Ok(())
    }
}

fn receipt_json(receipt: &TickReceipt, inputs: &[Option<u32>], deltas: &[String]) -> Value {
    let rows: Vec<Value> = receipt
        .rows
        .iter()
        .map(|row| {
            json!({
                "token": row.token,
                "channel": row.channel,
                "position": row.position,
                "key": row.key,
            })
        })
        .collect();
    json!({
        "tick": receipt.tick,
        "inputs": inputs,
        "emitted": receipt.emitted,
        "text_delta": deltas,
        "n_kv": receipt.n_kv,
        "rows": rows,
    })
}

/// Read one line, stopping just past `MAX_LINE_BYTES` so an oversized line is
/// reported instead of truncated or buffered whole.
fn read_bounded(input: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<usize> {
    line.clear();
    loop {
        let available = input.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let used = memchr::memchr(b'\n', available).map_or(available.len(), |at| at + 1);
        line.extend_from_slice(&available[..used]);
        input.consume(used);
        if line.last() == Some(&b'\n') || line.len() > MAX_LINE_BYTES {
            break;
        }
    }
    Ok(line.len())
}

fn run_script(driver: &mut Driver, mut input: impl BufRead, out: &mut impl Write) -> Result<()> {
    let mut line = Vec::new();
    let mut line_no = 0usize;
    loop {
        let read = read_bounded(&mut input, &mut line)?;
        if read == 0 {
            break;
        }
        line_no += 1;
        if read > MAX_LINE_BYTES {
            return Err(MultistreamGpuError::ScriptLineTooLarge {
                line: line_no,
                max_bytes: MAX_LINE_BYTES,
            }
            .into());
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let text = std::str::from_utf8(&line).map_err(|source| {
            MultistreamGpuError::ScriptLineInvalidUtf8 {
                line: line_no,
                source,
            }
        })?;
        let tick = parse_line(text, line_no, driver.vocab, driver.queues.len())?;
        if let Some(max) = driver.max_ticks {
            if driver.ticks >= max {
                return Err(MultistreamGpuError::ScriptExceedsMaxTicks {
                    line: line_no,
                    max,
                }
                .into());
            }
        }
        driver.step(tick, out).map_err(|source| {
            MultistreamGpuError::ScriptStepFailed {
                line: line_no,
                source,
            }
        })?;
    }
    summary(driver);
    Ok(())
}

fn run_interactive(
    driver: &mut Driver,
    mut input: impl BufRead,
    out: &mut impl Write,
) -> Result<()> {
    let mut line = Vec::new();
    loop {
        if let Some(max) = driver.max_ticks {
            if driver.ticks >= max {
                eprintln!("[multistream] stopped at --max-ticks {max}");
                break;
            }
        }
        eprint!("[tick {}] ", driver.ticks);
        io::stderr().flush()?;
        let read = read_bounded(&mut input, &mut line)?;
        if read == 0 {
            eprintln!();
            break;
        }
        if read > MAX_LINE_BYTES {
            eprintln!("[multistream] line exceeds {MAX_LINE_BYTES} bytes");
            continue;
        }
        let text = std::str::from_utf8(&line)?;
        let trimmed = text.trim();
        let started = driver.ticks;
        match trimmed {
            "" | "/idle" => driver.step(TickLine::idle(driver.queues.len()), out)?,
            "/quit" | "/exit" => break,
            "/interrupt" => {
                for queue in driver.queues.iter_mut() {
                    queue.clear();
                }
                eprintln!("[multistream] queues cleared");
            }
            "/reset" => {
                driver.reset()?;
                eprintln!("[multistream] reset");
            }
            "/config" => eprintln!("{}", driver.engine.report_config()),
            "/help" => eprintln!("{INTERACTIVE_HELP}"),
            command if command.starts_with('/') => {
                eprintln!("[multistream] unknown command {command:?}; /help lists them");
            }
            line if line.starts_with('{') => {
                match parse_line(line, driver.ticks as usize, driver.vocab, driver.queues.len()) {
                    Ok(tick) => driver.step(tick, out)?,
                    Err(error) => eprintln!("[multistream] {error}"),
                }
            }
            text => {
                let mut tick = TickLine::idle(driver.queues.len());
                tick.inputs[0] = Entry::Text(text.to_owned());
                driver.step(tick, out)?;
            }
        }
        if driver.ticks != started {
            echo(driver);
        }
    }
    summary(driver);
    Ok(())
}

fn echo(driver: &Driver) {
    let Some(receipt) = &driver.last else {
        return;
    };
    for (channel, (&id, delta)) in receipt.emitted.iter().zip(&receipt.text).enumerate() {
        if !delta.is_empty() {
            let layout = driver.engine.layout();
            eprintln!(
                "  {:16} {id} {delta:?}",
                layout.channels()[layout.outputs()[channel]].name
            );
        }
    }
}

fn summary(driver: &Driver) {
    eprintln!("[multistream] {} ticks, {} keys", driver.ticks, driver.n_kv);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(script: &str, vocab: Option<u32>) -> Result<TickLine> {
        parse_line(script, 1, vocab, 3)
    }


    #[test]
    fn lines_reject_bad_shapes_and_tokens() {
        for script in [
            "[]",
            "nope",
            r#"{"input":[null,null,null]}"#,
            r#"{"inputs":[null,null]}"#,
            r#"{"inputs":[null,null,null,null]}"#,
            r#"{"inputs":[null,null,null],"extra":1}"#,
            r#"{"inputs":[null,null,null],"interrupt":1}"#,
            r#"{"inputs":[null,-1,null]}"#,
            r#"{"inputs":[null,1.5,null]}"#,
            r#"{"inputs":[null,{},null]}"#,
            r#"{"inputs":["",null,null]}"#,
        ] {
            assert!(parse(script, None).is_err(), "accepted {script}");
        }
        assert!(parse(r#"{"inputs":[null,200058,null]}"#, Some(200058)).is_err());
        assert!(parse(r#"{"inputs":[null,200057,null]}"#, Some(200058)).is_ok());
        assert!(parse(r#"{"inputs":[null,4000000000,null]}"#, None).is_ok());
        assert!(parse(r#"{"inputs":[null,4294967296,null]}"#, None).is_err());
    }

    fn encode_chars(text: &str) -> Vec<u32> {
        text.chars().map(u32::from).collect()
    }

    #[test]
    fn string_queues_advance_in_parallel_and_interrupts_clear_them() {
        let mut queues = vec![VecDeque::new(); 3];
        let line = TickLine {
            inputs: vec![
                Entry::Text("ab".into()),
                Entry::Idle,
                Entry::Text("xy".into()),
            ],
            interrupt: false,
        };
        assert_eq!(
            resolve(&mut queues, line, encode_chars).unwrap(),
            [Some(u32::from('a')), None, Some(u32::from('x'))]
        );
        assert_eq!(
            resolve(&mut queues, TickLine::idle(3), encode_chars).unwrap(),
            [Some(u32::from('b')), None, Some(u32::from('y'))]
        );
        assert_eq!(
            resolve(&mut queues, TickLine::idle(3), encode_chars).unwrap(),
            [None, None, None]
        );

        let line = TickLine {
            inputs: vec![Entry::Text("ab".into()), Entry::Idle, Entry::Idle],
            interrupt: false,
        };
        resolve(&mut queues, line, encode_chars).unwrap();
        let blocked = TickLine {
            inputs: vec![Entry::Id(9), Entry::Idle, Entry::Idle],
            interrupt: false,
        };
        assert!(resolve(&mut queues, blocked, encode_chars).is_err());
        let interrupt = TickLine {
            inputs: vec![Entry::Id(9), Entry::Idle, Entry::Idle],
            interrupt: true,
        };
        assert_eq!(
            resolve(&mut queues, interrupt, encode_chars).unwrap(),
            [Some(9), None, None]
        );
    }

    #[test]
    fn bounded_reader_stops_at_newlines_eof_and_the_byte_cap() {
        let mut input = &b"a\n\nbc"[..];
        let mut line = Vec::new();
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 2);
        assert_eq!(line, b"a\n");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 1);
        assert_eq!(line, b"\n");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 2);
        assert_eq!(line, b"bc");
        assert_eq!(read_bounded(&mut input, &mut line).unwrap(), 0);
        assert!(line.is_empty());

        let oversized = vec![b'x'; MAX_LINE_BYTES + 10];
        let mut input = &oversized[..];
        assert_eq!(
            read_bounded(&mut input, &mut line).unwrap(),
            MAX_LINE_BYTES + 10
        );
    }

    #[test]
    fn text_deltas_keep_fragments_and_replace_broken_bytes() {
        let mut pending = Vec::new();
        pending.extend_from_slice(b"Hel");
        assert_eq!(take_text(&mut pending), "Hel");
        pending.extend_from_slice("lo ".as_bytes());
        pending.extend_from_slice(&"\u{20ac}".as_bytes()[..2]);
        assert_eq!(take_text(&mut pending), "lo ");
        pending.push("\u{20ac}".as_bytes()[2]);
        assert_eq!(take_text(&mut pending), "\u{20ac}");
        assert!(pending.is_empty());

        pending.extend_from_slice(b"\xffz");
        assert_eq!(take_text(&mut pending), "\u{FFFD}z");
        pending.extend_from_slice(&[0x82]);
        assert_eq!(take_text(&mut pending), "\u{FFFD}");
        assert!(pending.is_empty());
    }
}
