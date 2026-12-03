use super::*;
use crate::model::abi::{ArgPack, AttnArgs};
use crate::driver::{self, DevicePtr, LaunchConfig, PushKernelArg};
use crate::model::kernel::KernelId;

const VISIT: u32 = 11;
const FAR: usize = 35;
const TOP: usize = 24;
const POS: usize = (FAR + 8) * PAGE_ROWS - 1;
const ROWS: usize = 3;
const PAGES: usize = (POS + ROWS).div_ceil(PAGE_ROWS);
const PLANE: usize = PAGE_ROWS * NKV;
const CODE_BYTES: usize = 2 * PLANE * HD / 2;
const PAGE_BYTES: usize = CODE_BYTES + 4 * PLANE;
const Q: usize = 0;
const K: usize = Q + NH * HD;
const V: usize = K + NKV * HD;
const R: usize = V + NKV * HD;
const SINK: usize = R + 16 * NH;
const GATE: usize = SINK + NH;
const OUT: usize = GATE + NH * HD;
const PART: usize = OUT + NH * HD;
const STRIDE: usize = PART + PARTIAL_WORDS;
const LAST_BIAS: f64 = 0.1875;

fn season(head: usize, dim: usize) -> f64 {
    let mut x = VISIT.wrapping_mul(2_654_435_761)
        ^ (head as u32).wrapping_mul(2_246_822_519)
        ^ (dim as u32).wrapping_mul(3_266_489_917);
    x = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
    if (x ^ (x >> 13)) & 1 == 0 { 1. } else { -1. }
}

fn walsh(row: usize, col: usize) -> f64 {
    if (row & col).count_ones() % 2 == 0 {
        1.
    } else {
        -1.
    }
}

// The 35 far pages use a different strict permutation of amplitudes for every
// KV head. Equal adjacent rows and a single WHT coefficient make the expected
// WHT2 ranking analytic (without invoking the selector or sorting device scores).
fn amplitude(page: usize, head: usize) -> i64 {
    if page < 2 {
        (page + 1) as i64
    } else {
        (3 + ((page - 2) * [1, 2, 4, 5, 7, 8, 10, 13][head] + 3 * head) % (FAR - 2)) as i64
    }
}

fn components(page: usize, row: usize, head: usize, value: bool) -> [(usize, f64); 3] {
    if value {
        let a = ((page * 3 + row + head * 2) % 19) as f64 - 9.;
        let b = ((page + 2 * row + head) % 11) as f64 - 4.875;
        [(3, a), (61, b), (101, 1.125)]
    } else {
        [(head + 1, amplitude(page, head) as f64), (0, 0.), (0, 0.)]
    }
}

fn sample(page: usize, row: usize, head: usize, dim: usize, value: bool) -> f32 {
    let x: f64 = components(page, row, head, value)
        .into_iter()
        .map(|(i, x)| x * walsh(i, dim))
        .sum();
    (season(head, dim) * x / 256.) as f32
}

fn scalar_wht(values: &[f64; HD]) -> [f64; HD] {
    std::array::from_fn(|i| {
        (0..HD).map(|j| walsh(i, j) * values[j]).sum::<f64>() / (HD as f64).sqrt()
    })
}

fn pack_vector(values: &[f64; HD]) -> ([u8; HD / 2], u16) {
    let peak = values.iter().map(|v| (*v as f32).abs()).fold(0.0, f32::max);
    let scale = (peak / 7.).max(1e-7);
    let nibble = |x: f64| (((x as f32) / scale).round_ties_even().clamp(-7., 7.) + 8.) as u8;
    let code = std::array::from_fn(|i| nibble(values[2 * i]) | nibble(values[2 * i + 1]) << 4);
    // Fixture scales are positive, finite and normal in binary16.
    let exp = ((scale.to_bits() >> 23) & 255) as i32 - 127;
    assert!((-14..=15).contains(&exp));
    let sig = (f64::from(scale) * 2f64.powi(10 - exp)).round_ties_even() as u16;
    (code, ((exp + 14) as u16) * 1024 + sig)
}

fn packed_ref(page: usize, valid: usize) -> Vec<u8> {
    let mut out = vec![0; PAGE_BYTES];
    for value in [false, true] {
        for head in 0..NKV {
            for row in 0..valid {
                // Orthogonal Walsh columns isolate the three nonzero coefficients.
                let mut rotated = [0.; HD];
                for (i, x) in components(page, row, head, value) {
                    rotated[i] += x * (HD as f64).sqrt() / 256.;
                }
                let (code, scale) = pack_vector(&rotated);
                let i = (usize::from(value) * NKV + head) * PAGE_ROWS + row;
                let n = i * HD / 2;
                out[n..n + HD / 2].copy_from_slice(&code);
                out[CODE_BYTES + 2 * i..CODE_BYTES + 2 * i + 2]
                    .copy_from_slice(&scale.to_le_bytes());
            }
        }
    }
    out
}

fn decode(code: &[u8], scale: u16, dim: usize) -> f64 {
    let q = (code[dim / 2] >> ((dim % 2) * 4)) & 15;
    let sc = if scale == 0 {
        0.
    } else {
        (1. + f64::from(scale & 1023) / 1024.) * 2f64.powi(i32::from(scale >> 10) - 15)
    };
    (f64::from(q) - 8.) * sc
}

fn vector(page: &[u8], row: usize, head: usize, value: bool) -> [f64; HD] {
    let i = (usize::from(value) * NKV + head) * PAGE_ROWS + row;
    let scale_at = CODE_BYTES + 2 * i;
    let scale = u16::from_le_bytes(page[scale_at..scale_at + 2].try_into().unwrap());
    let code = &page[i * HD / 2..][..HD / 2];
    std::array::from_fn(|d| decode(code, scale, d))
}

fn centroid(page: &[u8], head: usize) -> [f64; HD] {
    let mut sum = [0.; HD];
    for i in 0..PAGE_ROWS {
        for (s, v) in sum.iter_mut().zip(vector(page, i, head, true)) {
            *s += v;
        }
    }
    let (code, scale) = pack_vector(&sum.map(|x| x / PAGE_ROWS as f64));
    std::array::from_fn(|d| decode(&code, scale, d))
}

fn selected(head: usize, negative: bool, page: usize) -> bool {
    let amp = amplitude(page, head) as usize;
    if negative {
        amp <= TOP
    } else {
        amp > FAR - TOP
    }
}

fn input(pos: usize, rows: usize, negative: bool) -> Vec<f32> {
    let mut a = vec![0.; rows * STRIDE];
    for (i, row) in a.chunks_exact_mut(STRIDE).rev().enumerate() {
        let abs = pos + i;
        for h in 0..NH {
            let g = h / 3;
            row[SINK + h] = (h % 3) as f32 * 0.125;
            row[R + h * 16] = (1 + h % 3) as f32 * 0.25;
            for d in 0..HD {
                row[Q + h * HD + d] = (if negative { -1. } else { 1. }
                    * season(g, d)
                    * walsh(g + 1, d)
                    * (1 + h % 3) as f64
                    / 32.) as f32;
                row[GATE + h * HD + d] = (d as f32 % 5. - 2.) * 0.25;
            }
        }
        for g in 0..NKV {
            for d in 0..HD {
                row[K + g * HD + d] = sample(abs / PAGE_ROWS, abs % PAGE_ROWS, g, d, false);
                row[V + g * HD + d] = sample(abs / PAGE_ROWS, abs % PAGE_ROWS, g, d, true);
            }
        }
    }
    a
}

fn rel_bias(distance: usize) -> f64 {
    (distance % 5) as f64 / 64. - 0.03125
}

fn attention_ref(
    pages: &[Vec<u8>],
    pos: usize,
    far: usize,
    sparse: bool,
    negative: bool,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(NH * HD);
    for h in 0..NH {
        let g = h / 3;
        let q = if negative { -1. } else { 1. } * (1 + h % 3) as f64 / 32.;
        let sink = (h % 3) as f64 * 0.125;
        let rel = (1 + h % 3) as f64 * 0.25;
        let mut total = 1.; // null-attention sink
        let mut vs = [0.; HD];
        for (page, packed) in pages.iter().enumerate().take(pos / PAGE_ROWS + 1) {
            let n = (pos + 1 - page * PAGE_ROWS).min(PAGE_ROWS);
            let background = sparse && page < far && !selected(g, negative, page);
            let key = vector(packed, 0, g, false)[g + 1];
            if background {
                // These fixture keys are row-constant, but the compressed centroid
                // still has its own FP16 scale and round-to-even quantization.
                let (code, sc) = pack_vector(&vector(packed, 0, g, false));
                let weight = (q * decode(&code, sc, g + 1) - sink).exp() * n as f64;
                total += weight;
                for (s, v) in vs.iter_mut().zip(centroid(packed, g)) {
                    *s += weight * v;
                }
            } else {
                for i in 0..n {
                    let distance = pos - page * PAGE_ROWS - i;
                    let relative = if distance < EXT {
                        rel * rel_bias(distance)
                    } else {
                        0.
                    };
                    let last = if distance == 0 { LAST_BIAS } else { 0. };
                    let weight = (q * key + relative + last - sink).exp();
                    total += weight;
                    for (s, v) in vs.iter_mut().zip(vector(packed, i, g, true)) {
                        *s += weight * v;
                    }
                }
            }
        }
        for (d, y) in scalar_wht(&vs).into_iter().enumerate() {
            let gate = (d % 5) as f64 * 0.25 - 0.5;
            output.push(y * season(g, d) / (total * (1. + (-gate).exp())));
        }
    }
    output
}

fn args(pos: usize, rows: usize) -> WhtArgs {
    let attn = AttnArgs {
        pos: pos as u32,
        q_off: Q as u32,
        k_off: K as u32,
        v_off: V as u32,
        r_off: R as u32,
        sink_off: SINK as u32,
        gate_off: GATE as u32,
        out_off: OUT as u32,
        part_off: PART as u32,
        qclip_w: 0,
        relclip_w: (NH * HD * 4) as u32,
        relbias_w: (NH * (HD + 16) * 4) as u32,
        lastbias: LAST_BIAS as f32,
        ..AttnArgs::default()
    };
    WhtArgs {
        chunk: PagedArgs::new(
            attn,
            ((rows - 1) * STRIDE) as u32,
            STRIDE as u32,
            &vec![1.; rows],
        ),
        visit: VISIT,
        mode: Mode::Kv4,
        page_start: 0,
        valid_rows: 0,
        first_row: 0,
        row_count: 0,
        dc_mean: [0, 0],
    }
}

#[test]
#[ignore = "requires an explicitly assigned ROCm or CUDA GPU; no model required"]
fn cuda_hip_kv4_oracle() -> Result<()> {
    let ctx = driver::new_context(driver::device_ordinal()?)?;
    driver::validate_device(&ctx)?;
    let stream = ctx.new_stream()?;
    let module = driver::load_module(
        &ctx,
        include_bytes!(concat!(env!("OUT_DIR"), "/wht_attention.module")),
    )?;
    let mut raw_params = vec![1.; NH * (HD + 16)];
    raw_params.extend((0..EXT).flat_map(|d| {
        let mut row = [0.; 16];
        row[0] = rel_bias(d) as f32;
        row
    }));
    let params = stream.clone_htod(&raw_params)?;
    let null = 0u64;
    let launch =
        |id: KernelId, packed: ArgPack, arena: &mut Buffer<f32>, grid, threads| -> Result<()> {
            let fun = module.load_function(id.name())?;
            let mut builder = stream.launch_builder(&fun);
            builder
                .arg(&null)
                .arg(&params)
                .arg(arena)
                .arg(&null)
                .arg(&null)
                .arg(&null)
                .arg(&packed);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: grid,
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: 0,
                })?
            };
            Ok(())
        };
    let mut page_buffers: Vec<Buffer<u16>> = (0..PAGES)
        .map(|_| stream.alloc_zeros(PAGE_BYTES / 2))
        .collect::<std::result::Result<_, _>>()?;
    let addresses: Vec<u64> = page_buffers
        .iter()
        .map(|pg| pg.device_ptr(&stream).0 as u64)
        .collect();
    let page_table = stream.clone_htod(&addresses)?;
    let summary: Buffer<u32> = stream.alloc_zeros(PAGES * SUMMARY_WORDS)?;
    let words = FAR.div_ceil(32);
    let select_buf: Buffer<u32> = stream.alloc_zeros(NKV * (FAR + words))?;
    let union_buf: Buffer<u32> = stream.alloc_zeros(words)?;
    let partial: Buffer<f32> = stream.alloc_zeros(B1_PARTIAL_WORDS)?;
    let summary_addr = address(summary.device_ptr(&stream).0 as usize);
    let select_addr = address(select_buf.device_ptr(&stream).0 as usize);
    let partial_addr = partial.device_ptr(&stream).0 as usize;
    let sparse = |base| SparseArgs {
        base,
        summary: summary_addr,
        work: select_addr,
        pins: [0, 0],
        counters: [0, 0],
        style: 1,
        far: FAR as u32,
        top: TOP as u32,
        words: words as u32,
        use_centroids: 1,
    };
    // Append across every page boundary, including a final 1+2 tail crossing.
    let mut pos = 0;
    while pos < POS + ROWS {
        let rows = if pos == POS {
            ROWS
        } else {
            (POS - pos).min(127)
        };
        let base = args(pos, rows);
        let mut arena = stream.clone_htod(&input(pos, rows, false))?;
        let start = pos / PAGE_ROWS;
        let view = page_table.slice(start..);
        let table = view.device_ptr(&stream).0 as usize;
        let fold = FoldArgs::new(
            base,
            Some(sparse(base)),
            table,
            0,
            start..(pos + rows).div_ceil(PAGE_ROWS),
            rows,
            true,
        );
        launch(
            KernelId::WhtAppendChunk,
            ArgPack::new(&[fold]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let sealed = (pos + rows) / PAGE_ROWS - start;
        if sealed > 0 {
            launch(
                KernelId::WhtSealChunk,
                ArgPack::new(&[fold]),
                &mut arena,
                (NKV as u32, sealed as u32, 1),
                128,
            )?;
        }
        pos += rows;
    }
    stream.synchronize()?;
    let mut pages = Vec::new();
    for (i, b) in page_buffers.iter().enumerate() {
        let valid = (POS + ROWS - i * PAGE_ROWS).min(PAGE_ROWS);
        let expected = packed_ref(i, valid);
        let data = stream.clone_dtoh(b)?;
        stream.synchronize()?;
        let bytes: Vec<_> = data.into_iter().flat_map(u16::to_le_bytes).collect();
        assert_eq!(bytes.len(), expected.len());
        if let Some(at) = bytes.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "packed page {i}, byte {at}: got {:02x}, expected {:02x}",
                bytes[at], expected[at]
            );
        }
        pages.push(expected);
    }
    assert_eq!(far_pages(POS), FAR);
    let dir = tempfile::tempdir()?;
    let mut cold = cold::Cold::new(
        cold::Backing::new(
            PAGE_BYTES,
            PAGE_BYTES as u64,
            ((FAR - 1) * PAGE_BYTES) as u64,
            Some(dir.path().to_owned()),
        ),
        false,
    );
    let places: Vec<_> = page_buffers
        .drain(..FAR)
        .map(|page| cold.spill(&stream, &page, |_| Ok(()), |_| {}))
        .collect::<Result<_>>()?;
    assert_eq!(
        cold.bytes(),
        [PAGE_BYTES as u64, ((FAR - 1) * PAGE_BYTES) as u64]
    );
    assert_eq!(cold.traffic.d2h, (FAR * PAGE_BYTES) as u64);
    let mut max_err = 0.0f64;
    for (is_sparse, rows, negative) in [(false, 1, false), (true, 1, false), (true, ROWS, true)] {
        let base = args(POS, rows);
        let selection = is_sparse.then(|| sparse(base));
        let mut arena = stream.clone_htod(&input(POS, rows, negative))?;
        launch(
            KernelId::WhtQuery,
            ArgPack::new(&[base]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let union = if let Some(s) = selection {
            launch(
                KernelId::WhtSelect,
                ArgPack::new(&[s]),
                &mut arena,
                (1, NKV as u32, 1),
                256,
            )?;
            let fetch = FetchArgs::new(s, union_buf.device_ptr(&stream).0 as usize, words);
            launch(
                KernelId::WhtFetchUnion,
                ArgPack::new(&[fetch]),
                &mut arena,
                (1, 1, 1),
                128,
            )?;
            let masks = stream.clone_dtoh(&select_buf)?;
            let union = stream.clone_dtoh(&union_buf)?;
            stream.synchronize()?;
            let mut expected_union = vec![0; words];
            let mut ids = Vec::new();
            for g in 0..NKV {
                let start = g * (FAR + words) + FAR;
                let actual = &masks[start..start + words];
                let mut expected = vec![0; words];
                let mut head_ids = Vec::new();
                for p in (0..FAR).filter(|&p| selected(g, negative, p)) {
                    expected[p / 32] |= 1 << (p % 32);
                    expected_union[p / 32] |= 1 << (p % 32);
                    head_ids.push(p);
                }
                assert_eq!(head_ids.len(), TOP);
                assert_eq!(actual, expected, "selector head {g}, rows {rows}");
                ids.push(head_ids);
            }
            assert_eq!(union, expected_union);
            eprintln!("KV4 rows={rows}, selected={ids:?}, union={union:08x?}");
            Some(union)
        } else {
            None
        };
        let end = (POS + rows).div_ceil(PAGE_ROWS);
        let h2d = cold.traffic.h2d;
        let skipped = cold.traffic.skipped_cold;
        let ram = cold.traffic.ram_read;
        let disk = cold.traffic.disk_read;
        let needs = |p: usize| {
            union
                .as_ref()
                .is_none_or(|u| u[p / 32] & (1 << (p % 32)) != 0)
        };
        let cold_windows = (0..FAR)
            .step_by(cold::FETCH_PAGES)
            .map(|p| (p..(p + cold::FETCH_PAGES).min(FAR), false));
        // Real decode partial merges across each cold window and the hot tail.
        for (batch, (range, emit)) in cold_windows.chain([(FAR..end, true)]).enumerate() {
            let hot;
            let staged;
            let (table, guard) = if emit {
                hot = page_table.slice(range.start..);
                hot.device_ptr(&stream)
            } else {
                let wanted: Vec<_> = range
                    .clone()
                    .map(|p| needs(p).then_some(places[p]))
                    .collect();
                staged = cold.fetch_batch(&stream, &wanted, batch % 2)?;
                staged.device_ptr(&stream)
            };
            let table = table as usize;
            let (_, tiles) = fold_shape(range.len(), rows);
            let fold = FoldArgs::new(base, selection, table, partial_addr, range, rows, emit);
            launch(
                KernelId::WhtFoldPagesKv4,
                ArgPack::new(&[fold]),
                &mut arena,
                (rows as u32, NKV as u32, tiles as u32),
                128,
            )?;
            if tiles > 1 {
                launch(
                    KernelId::WhtMergePages,
                    ArgPack::new(&[fold]),
                    &mut arena,
                    (1, NH as u32, 1),
                    128,
                )?;
            }
            drop(guard);
        }
        let fetched = (0..FAR).filter(|&p| needs(p)).count();
        let read = (fetched * PAGE_BYTES) as u64;
        assert_eq!(cold.traffic.h2d - h2d, read);
        assert_eq!(cold.traffic.skipped_cold - skipped, (FAR - fetched) as u64);
        assert_eq!(
            cold.traffic.ram_read - ram,
            u64::from(needs(0)) * PAGE_BYTES as u64
        );
        assert_eq!(
            cold.traffic.disk_read - disk,
            read - u64::from(needs(0)) * PAGE_BYTES as u64
        );
        eprintln!("KV4 rows={rows}, sparse={is_sparse}, fetched={fetched}/{FAR}, h2d={read} bytes");
        let data = stream.clone_dtoh(&arena)?;
        stream.synchronize()?;
        for r in 0..rows {
            let expected = attention_ref(&pages, POS + r, FAR, is_sparse, negative);
            let got = &data[(rows - 1 - r) * STRIDE + OUT..][..NH * HD];
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                let err = (f64::from(a) - b).abs();
                assert!(
                    err < 2e-6,
                    "attention sparse={is_sparse} row={r} coord={i}: {a} vs {b}"
                );
                max_err = max_err.max(err);
            }
        }
    }
    // Verify GPU-resident ColdCache single-pass fold matches reference and hits 100% on reuse.
    let dir_cached = tempfile::tempdir()?;
    let mut cached_cold = cold::Cold::new(
        cold::Backing::new(
            PAGE_BYTES,
            (FAR * PAGE_BYTES) as u64,
            (FAR * PAGE_BYTES) as u64,
            Some(dir_cached.path().to_owned()),
        ),
        false,
    )
    .with_cache_reserve(64);
    let cached_places: Vec<_> = (0..FAR)
        .map(|i| {
            let words = cold.read_page(places[i])?;
            cached_cold.spill_host(&stream, &words, |_| Ok(()))
        })
        .collect::<Result<_>>()?;
    for pass in 0..2 {
        let rows = ROWS;
        let base = args(POS, rows);
        let selection = Some(sparse(base));
        let mut arena = stream.clone_htod(&input(POS, rows, true))?;
        launch(
            KernelId::WhtQuery,
            ArgPack::new(&[base]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        let s = selection.unwrap();
        launch(
            KernelId::WhtSelect,
            ArgPack::new(&[s]),
            &mut arena,
            (1, NKV as u32, 1),
            256,
        )?;
        let fetch = FetchArgs::new(s, union_buf.device_ptr(&stream).0 as usize, words);
        launch(
            KernelId::WhtFetchUnion,
            ArgPack::new(&[fetch]),
            &mut arena,
            (1, 1, 1),
            128,
        )?;
        let union = stream.clone_dtoh(&union_buf)?;
        stream.synchronize()?;
        let selected_cold: Vec<_> = (0..FAR)
            .filter(|&p| union[p / 32] & (1 << (p % 32)) != 0)
            .map(|p| (p, cached_places[p]))
            .collect();
        let h2d_before = cached_cold.traffic.h2d;
        let hits_before = cached_cold.traffic.cache_hits;
        let table_buf = cached_cold
            .fetch_cached_range(&stream, FAR, &selected_cold)?
            .expect("ColdCache should be allocated for 64-page reserve");
        let (cold_ptr, cold_guard) = table_buf.device_ptr(&stream);
        let fold_cold = FoldArgs::new(
            base,
            selection,
            cold_ptr as usize,
            partial_addr,
            0..FAR,
            rows,
            false,
        );
        launch(
            KernelId::WhtFoldPagesKv4,
            ArgPack::new(&[fold_cold]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        drop(cold_guard);
        let end = (POS + rows).div_ceil(PAGE_ROWS);
        let hot = page_table.slice(FAR..);
        let (hot_ptr, hot_guard) = hot.device_ptr(&stream);
        let fold_hot = FoldArgs::new(
            base,
            selection,
            hot_ptr as usize,
            partial_addr,
            FAR..end,
            rows,
            true,
        );
        launch(
            KernelId::WhtFoldPagesKv4,
            ArgPack::new(&[fold_hot]),
            &mut arena,
            (rows as u32, NKV as u32, 1),
            128,
        )?;
        drop(hot_guard);
        let data = stream.clone_dtoh(&arena)?;
        stream.synchronize()?;
        if pass == 0 {
            assert_eq!(
                cached_cold.traffic.h2d - h2d_before,
                (selected_cold.len() * PAGE_BYTES) as u64
            );
            assert_eq!(cached_cold.traffic.cache_hits - hits_before, 0);
        } else {
            assert_eq!(cached_cold.traffic.h2d - h2d_before, 0);
            assert_eq!(
                cached_cold.traffic.cache_hits - hits_before,
                selected_cold.len() as u64
            );
        }
        for r in 0..rows {
            let expected = attention_ref(&pages, POS + r, FAR, true, true);
            let got = &data[(rows - 1 - r) * STRIDE + OUT..][..NH * HD];
            for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                let err = (f64::from(a) - b).abs();
                assert!(
                    err < 2e-6,
                    "cached cold attention pass={pass} row={r} coord={i}: {a} vs {b}"
                );
                max_err = max_err.max(err);
            }
        }
    }
    eprintln!(
        "KV4 verified {} exact packed bytes (including zeroed tail); max abs attention error {max_err:.3e}",
        PAGES * PAGE_BYTES
    );
    Ok(())
}
