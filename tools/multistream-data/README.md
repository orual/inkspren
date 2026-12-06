# `tools/multistream-data` — Multi-Stream LoRA Dataset Pipeline

Builds causally-verified 7-channel multi-stream datasets for Inkspren `.imsa` LoRA training (and any other multi-stream model via swappable `ModelProfile` renderers).

## Architecture

1. **Model-Agnostic Causal Event IR (`schema.py`)**
   - Canonical 7 channels matching `crates/inkspren-core/src/multistream/tick.rs`:
     - Inputs (sparse): `user_input`, `agent_msg_input`, `tool_input`
     - Outputs (dense, `SILENCE` when idle): `thinking`, `user_output`, `agent_msg_output`, `tool_calls`
   - Zero model-specific token IDs or magic strings baked into the IR; spans carry typed `content` (`text`, `thinking`, `tool_call`, `tool_result`, `peer_msg`), `eom`, and explicit `depends_on` edges (`after_end`, `after_start`, `after_fraction`).
2. **Hard Causality Verifier & ASAP Parallel Scheduler (`causality.py`)**
   - Enforces Inkspren's exact 1-tick cross-channel causal lag (`B.start_tick >= A.end_tick + 1` for `after_end`), channel non-overlap, `tool_result` after `tool_call`, `agent_msg_input` after `agent_msg_output`, and no output before first input.
   - `schedule_asap()` packs independent spans concurrently across channels (talk-while-work, think-while-talk, parallel tool calls & peer handoffs).
3. **Privacy Scrubber (`scrub.py`)**
   - Redacts API keys, JWTs, private keys, emails, and local `/home/orual` paths on local Polytoken / Harbor logs. All raw & processed data lives under gitignored `data/multistream/`.
4. **Programmatic Ingesters**
   - `ingest_polytoken.py`: Mines `/home/orual/.local/share/polytoken/sessions/*/log.jsonl` **without truncating tool outputs**, routing `subagent`, `message_subagent`, `subagent_spawn*`, `subagent_complete`, and `notification` onto `agent_msg_output` / `agent_msg_input`.
   - `ingest_stream_data.py`: Maps `JonasGeiping/stream-data` (distilling grounded cognitive columns `Synthesis`/`Analytical`/`Skeptical` + `User`/`Output` runs).
   - `ingest_agent_traces.py`: Ingests local Inkspren Harbor benchmark traces (`harbor`) and HuggingFace `messages` agent-trace datasets (`hf`).
5. **Subagent Fine-Grained Retiming & Synthetic Generation**
   - `retime_workflow.py`: `run_workflow` fan-out (`flash` subagents) that splits monolithic assistant turns into causally-valid streaming chunks (`eom: false` early acks, think-while-talk, speculative incomplete-info thinking, grounded thinking synthesis for opaque reasoning turns), gated by `verify_causality()`.
   - `synthetic_workflow.py`: `run_workflow` fan-out synthesizing edge-case 7-channel episodes (mid-stream interrupts, parallel peer + tool + user-chat, tool error recovery, crisp silence discipline).
6. **Native Inkspren Tokenizer & Renderer (`render.py`, `build_dataset.py`)**
   - Uses `crates/inkspren-core/examples/tokenize_batch.rs` directly against the GGUF tokenizer for zero-mismatch, native-speed tokenization.
   - Emits `Rows.teacher`-compatible 7-channel JSONL (`train.jsonl`, `val.jsonl`, `manifest.json`) with swappable `ModelProfile`s (`INKLING_NATIVE`, `INKLING_STOCK`, or custom).

## Quick Commands

```sh
# 1. Build native zero-GPU GGUF batch tokenizer
cargo build --release -p inkspren-core --example tokenize_batch

# 2. Run unit tests
.venv-rocm/bin/python tools/multistream-data/test_pipeline.py

# 3. Mine local Polytoken logs (untruncated, scrubbed)
.venv-rocm/bin/python tools/multistream-data/ingest_polytoken.py \
  --out data/multistream/ir/polytoken_all.jsonl

# 4. Ingest JonasGeiping/stream-data + local Harbor traces
.venv-rocm/bin/python tools/multistream-data/ingest_stream_data.py \
  --out data/multistream/ir/stream_data.jsonl --max-episodes 500
.venv-rocm/bin/python tools/multistream-data/ingest_agent_traces.py harbor \
  --out data/multistream/ir/harbor_bench.jsonl

# 5. Render verified IR episodes into native Inkspren 7-channel ticks
.venv-rocm/bin/python tools/multistream-data/build_dataset.py \
  --inputs data/multistream/ir/*.jsonl \
  --out-dir data/multistream/rendered/inkling_native
```
