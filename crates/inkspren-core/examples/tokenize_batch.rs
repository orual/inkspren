//! Zero-GPU batch tokenizer using inkspren-core's native GGUF Tokenizer.
//!
//! Usage:
//!   tokenize_batch /path/to/model.gguf < requests.jsonl > responses.jsonl
//!
//! Each stdin line is JSON: {"text": "...", "parse_special": true}
//! Each stdout line is JSON: {"ids": [1, 2, 3]}

use std::io::{self, BufRead, BufWriter, Write};

use inkspren_core::{gguf::Gguf, tokenizer::Tokenizer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = std::env::args()
        .nth(1)
        .ok_or("usage: tokenize_batch <model.gguf>")?;
    let gguf = Gguf::open(&model_path)?;
    let tk = Tokenizer::load(&gguf);

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: serde_json::Value = serde_json::from_str(trimmed)?;
        if let Some(ids_val) = req.get("decode_ids").and_then(|v| v.as_array()) {
            let mut pieces = Vec::with_capacity(ids_val.len());
            for v in ids_val {
                let id = v.as_u64().ok_or("decode_ids elements must be u32")? as u32;
                let bytes = tk.decode_bytes(id);
                pieces.push(String::from_utf8_lossy(bytes).into_owned());
            }
            serde_json::to_writer(&mut out, &serde_json::json!({ "pieces": pieces }))?;
            out.write_all(b"\n")?;
            out.flush()?;
            continue;
        }
        let text = req
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or("missing string field 'text' or array field 'decode_ids'")?;
        let parse_special = req
            .get("parse_special")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let ids = tk.encode(text, parse_special);
        serde_json::to_writer(&mut out, &serde_json::json!({ "ids": ids }))?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    out.flush()?;
    Ok(())
}
