use crate::experts::dispatch::{stack_span, ExpertRows};
use crate::model::{
    Iq3Experts, RuntimeModel, E, FF, LOOP_END, LOOP_START, NEXP, N_PHYS, TOPK,
};
use crate::experts::ExpertAddress;
use crate::Result;
use crate::driver::{Buffer, DevicePtr, Event, Function, LaunchConfig, PushKernelArg, Stream};
use std::{ops::Range, sync::Arc};

const MASK_WORDS: usize = NEXP / u32::BITS as usize;
const _: () = assert!(NEXP == 128);

#[derive(Clone)]
pub(crate) struct Bank {
    dense: usize,
    size: usize,
    stacks: [Stack; 2],
}

#[derive(Clone)]
struct Stack {
    at: usize,
    stride: usize,
    guard: Range<usize>,
}

impl Bank {
    fn bind(weights: &Iq3Experts, size: usize) -> Result<Self> {
        let (gu, down) = weights.matrices();
        let gu = (stack_span(gu, E, size)?, gu.expert_bytes as usize);
        let down = (stack_span(down, FF, size)?, down.expert_bytes as usize);
        if gu.0.end > down.0.start || down.0.end.next_multiple_of(128) != size {
            return Err(crate::ModelError::ExpertsMustFormTail.into());
        }
        let dense = gu.0.start;
        let stack = |(range, stride): (Range<usize>, usize)| Stack {
            at: range.start - dense,
            stride,
            guard: range.start - dense + stride * NEXP..range.end - dense,
        };
        Ok(Self {
            dense,
            size: size - dense,
            stacks: [stack(gu), stack(down)],
        })
    }

    pub(crate) fn dense_bytes(&self) -> usize {
        self.dense
    }
}

pub(crate) struct Placement {
    pub(crate) banks: [Option<Bank>; N_PHYS],
    pub(crate) stage_bytes: usize,
}

impl Placement {
    pub(crate) fn plan(model: &RuntimeModel, budget: usize) -> Result<Option<Self>> {
        let total: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != crate::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        if total <= budget {
            return Ok(None);
        }

        let mut banks = Vec::with_capacity(N_PHYS);
        for (index, layer) in model.layers.iter().enumerate() {
            let experts = layer
                .experts
                .iq3()
                .expect("IQ3 placement requires IQ3 weights");
            banks.push(Bank::bind(experts, model.weights[index].size())?);
        }
        let sizes: [usize; N_PHYS] = std::array::from_fn(|i| banks[i].size);
        let fixed = total - sizes.iter().sum::<usize>();
        let available = budget.saturating_sub(Spill::metadata_bytes());
        let (cold, stage_bytes) = select_banks(sizes, fixed, available).ok_or_else(|| {
            crate::ModelError::WeightBudgetTooSmall {
                fixed_bytes: fixed,
                staging_bytes: sizes.iter().copied().max().unwrap() + Spill::metadata_bytes(),
                budget,
            }
        })?;
        let mut banks = banks.into_iter();
        Ok(Some(Self {
            banks: std::array::from_fn(|i| {
                let bank = banks.next().unwrap();
                cold[i].then_some(bank)
            }),
            stage_bytes,
        }))
    }
}

fn select_banks<const N: usize>(
    sizes: [usize; N],
    fixed: usize,
    available: usize,
) -> Option<([bool; N], usize)> {
    let mut cold = [true; N];
    let largest = |cold: &[bool; N]| {
        sizes
            .iter()
            .zip(cold)
            .filter_map(|(&bytes, &cold)| cold.then_some(bytes))
            .max()
            .unwrap_or(0)
    };
    let mut stage = largest(&cold);
    let mut resident = fixed;
    if resident + stage > available {
        return None;
    }
    for i in (LOOP_START..LOOP_END)
        .filter(|&i| i < N)
        .chain((0..N).filter(|i| !(LOOP_START..LOOP_END).contains(i)))
    {
        cold[i] = false;
        let next_stage = largest(&cold);
        if resident + sizes[i] + next_stage <= available {
            resident += sizes[i];
            stage = next_stage;
        } else {
            cold[i] = true;
        }
    }
    Some((cold, stage))
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct Traffic {
    pub calls: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
}

/// Mode B per-expert Zipf hot cache on GPU across cold expert banks.
/// Enabled via `INK_EXPERT_HOT_SLOTS=<N>` (e.g. `256` or `384`).
struct HotExpertCache {
    pool: Buffer<u8>,
    gu_slot: usize,
    slot_bytes: usize,
    lookup: [[Option<u16>; NEXP]; N_PHYS],
    owner: Vec<Option<(usize, usize)>>,
    freq: Vec<u32>,
    last: Vec<u64>,
    tick: u64,
}

impl HotExpertCache {
    fn new(stream: &Arc<Stream>, banks: &[Option<Bank>; N_PHYS], slots: usize) -> Result<Option<Self>> {
        if slots == 0 {
            return Ok(None);
        }
        let slots = slots.clamp(16, 2048);
        let (mut gu_max, mut dn_max) = (0usize, 0usize);
        for bank in banks.iter().flatten() {
            gu_max = gu_max.max(bank.stacks[0].stride + bank.stacks[0].guard.len());
            dn_max = dn_max.max(bank.stacks[1].stride + bank.stacks[1].guard.len());
        }
        if gu_max == 0 || dn_max == 0 {
            return Ok(None);
        }
        let gu_slot = gu_max.next_multiple_of(128);
        let down_slot = dn_max.next_multiple_of(128);
        let slot_bytes = gu_slot + down_slot;
        let total = slots * slot_bytes;
        let pool = stream.alloc_zeros(total)?;
        eprintln!(
            "[expert-spill] Mode B Zipf hot cache enabled: slots={slots} ({:.1} MiB GPU, {:.2} MiB/expert)",
            total as f64 / (1024.0 * 1024.0),
            slot_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(Some(Self {
            pool,
            gu_slot,
            slot_bytes,
            lookup: [[None; NEXP]; N_PHYS],
            owner: vec![None; slots],
            freq: vec![0; slots],
            last: vec![0; slots],
            tick: 0,
        }))
    }

    fn bytes(&self) -> usize {
        self.pool.len()
    }

    fn slot_addrs(&self, base: u64, slot: usize) -> ExpertAddress {
        let off = (slot * self.slot_bytes) as u64;
        ExpertAddress {
            gu: base + off,
            down: base + off + self.gu_slot as u64,
        }
    }

    /// Pick a free slot, or evict the coldest LFU/LRU slot not in `protected_want` for `layer`.
    fn pick_victim(&self, layer: usize, protected_want: u128) -> usize {
        if let Some(free) = self.owner.iter().position(Option::is_none) {
            return free;
        }
        let mut best_slot = 0usize;
        let mut best_key = (u32::MAX, u64::MAX);
        for (idx, owner) in self.owner.iter().enumerate() {
            if let Some((ol, oe)) = *owner {
                if ol == layer && (protected_want & (1u128 << oe)) != 0 {
                    continue;
                }
            }
            let key = (self.freq[idx], self.last[idx]);
            if key < best_key {
                best_key = key;
                best_slot = idx;
            }
        }
        best_slot
    }

    fn upload_into_slot(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        bank: &Bank,
        layer: usize,
        expert: usize,
        slot: usize,
    ) -> Result<u64> {
        if let Some((old_l, old_e)) = self.owner[slot].take() {
            self.lookup[old_l][old_e] = None;
        }
        let off = slot * self.slot_bytes;
        let gu = &bank.stacks[0];
        let gu_src = model.weights[layer].packed_span(
            &model.g,
            bank.dense + gu.at + expert * gu.stride,
            gu.stride,
        );
        stream.memcpy_htod(gu_src, &mut self.pool.slice_mut(off..off + gu.stride))?;
        let dn = &bank.stacks[1];
        let dn_src = model.weights[layer].packed_span(
            &model.g,
            bank.dense + dn.at + expert * dn.stride,
            dn.stride,
        );
        stream.memcpy_htod(
            dn_src,
            &mut self.pool.slice_mut(off + self.gu_slot..off + self.gu_slot + dn.stride),
        )?;
        self.owner[slot] = Some((layer, expert));
        self.lookup[layer][expert] = Some(slot as u16);
        self.freq[slot] = 1;
        self.last[slot] = self.tick;
        Ok((gu.stride + dn.stride) as u64)
    }

    fn decay_if_needed(&mut self) {
        if self.tick & 4095 == 0 {
            for f in &mut self.freq {
                *f = (*f >> 1).max(1);
            }
        }
    }
}

/// Mode C async double-buffered layer-prefetch ring for wide prefill across cold banks.
/// Enabled via `INK_EXPERT_PREFETCH=1` (opt-in). Overlaps H2D upload of cold Layer `L_next`
/// on a dedicated HIP copy stream with Layer `L`'s GPU compute on the main stream.
struct PrefetchRing {
    copy_stream: Arc<Stream>,
    alt_stage: Buffer<u8>,
    ready: Event,
    done: Event,
    pending: Option<(usize, u128)>,
    hits: u64,
}

impl PrefetchRing {
    fn new(stream: &Arc<Stream>, stage_bytes: usize, enabled: bool) -> Result<Option<Self>> {
        if !enabled || stage_bytes == 0 {
            return Ok(None);
        }
        let ctx = stream.context();
        let copy_stream = ctx.new_stream()?;
        let alt_stage = unsafe { stream.alloc(stage_bytes)? };
        let ready = ctx.new_event(None)?;
        let done = ctx.new_event(None)?;
        eprintln!(
            "[expert-spill] Mode C async layer-prefetch enabled ({:.1} MiB double-buffer on copy stream)",
            stage_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(Some(Self {
            copy_stream,
            alt_stage,
            ready,
            done,
            pending: None,
            hits: 0,
        }))
    }

    fn bytes(&self) -> usize {
        self.alt_stage.len()
    }
}

pub(crate) struct Spill {
    banks: [Option<Bank>; N_PHYS],
    mask: Buffer<u32>,
    stage: Buffer<u8>,
    hot: Option<HotExpertCache>,
    prefetch: Option<PrefetchRing>,
    table: Buffer<ExpertAddress>,
    layer: Option<usize>,
    loaded: u128,
    pub(crate) traffic: Traffic,
}

impl Spill {
    fn metadata_bytes() -> usize {
        (MASK_WORDS + 1) * size_of::<u32>() + NEXP * size_of::<ExpertAddress>()
    }

    pub(crate) fn new(
        stream: &Arc<Stream>,
        layout: Placement,
        hot_slots: usize,
        prefetch_enabled: bool,
    ) -> Result<Self> {
        let hot = HotExpertCache::new(stream, &layout.banks, hot_slots)?;
        let prefetch = PrefetchRing::new(stream, layout.stage_bytes, prefetch_enabled)?;
        Ok(Self {
            banks: layout.banks,
            mask: stream.alloc_zeros(MASK_WORDS + 1)?,
            stage: unsafe { stream.alloc(layout.stage_bytes)? },
            hot,
            prefetch,
            table: unsafe { stream.alloc(NEXP)? },
            layer: None,
            loaded: 0,
            traffic: Traffic::default(),
        })
    }

    pub(crate) fn cold(&self, layer: usize) -> bool {
        self.banks[layer].is_some()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.stage.len()
            + self.hot.as_ref().map_or(0, HotExpertCache::bytes)
            + self.prefetch.as_ref().map_or(0, PrefetchRing::bytes)
    }

    fn consume_prefetched(&mut self, stream: &Arc<Stream>, layer: usize) -> Result<bool> {
        let Some(pf) = self.prefetch.as_mut() else {
            return Ok(false);
        };
        if let Some((pf_layer, pf_loaded)) = pf.pending {
            if pf_layer == layer {
                stream.wait(&pf.ready)?;
                std::mem::swap(&mut self.stage, &mut pf.alt_stage);
                self.layer = Some(layer);
                self.loaded = pf_loaded;
                pf.pending = None;
                pf.hits += 1;
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn kick_prefetch_next(
        &mut self,
        stream: &Arc<Stream>,
        model: &RuntimeModel,
        after_layer: usize,
    ) -> Result<()> {
        let Some(next_layer) = (after_layer + 1..N_PHYS).find(|&l| self.banks[l].is_some()) else {
            return Ok(());
        };
        let Some(pf) = self.prefetch.as_mut() else {
            return Ok(());
        };
        if pf.pending.is_some_and(|(l, _)| l == next_layer) {
            return Ok(());
        }
        let next_bank = self.banks[next_layer].as_ref().unwrap();
        let mut need = u128::MAX;
        if let Some(hot) = self.hot.as_ref() {
            for e in 0..NEXP {
                if hot.lookup[next_layer][e].is_some() {
                    need &= !(1u128 << e);
                }
            }
        }
        if need == 0 {
            return Ok(());
        }
        pf.done.record(stream)?;
        pf.copy_stream.wait(&pf.done)?;
        for stack in &next_bank.stacks {
            pf.copy_stream
                .memset_zeros(&mut pf.alt_stage.slice_mut(stack.guard.clone()))?;
            for experts in crate::device::expert_runs(need) {
                let start = stack.at + experts.start * stack.stride;
                let end = stack.at + experts.end * stack.stride;
                let src = model.weights[next_layer]
                    .packed_span(&model.g, next_bank.dense + start, end - start);
                pf.copy_stream
                    .memcpy_htod(src, &mut pf.alt_stage.slice_mut(start..end))?;
                self.traffic.bytes += (end - start) as u64;
            }
        }
        pf.ready.record(&pf.copy_stream)?;
        pf.pending = Some((next_layer, need));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage<'a>(
        &'a mut self,
        stream: &Arc<Stream>,
        gather: &Function,
        model: &RuntimeModel,
        layer: usize,
        arena: &Buffer<f32>,
        rows: ExpertRows,
        first: usize,
    ) -> Result<&'a Buffer<ExpertAddress>> {
        let bank = self.banks[layer].clone().unwrap();
        let stride = rows.stride;
        let first = u32::try_from(first)?;
        let count = u32::try_from(rows.tokens)? - first;
        let routes = u32::try_from(rows.routes)?;
        stream.memset_zeros(&mut self.mask)?;
        unsafe {
            stream
                .launch_builder(gather)
                .arg(arena)
                .arg(&routes)
                .arg(&stride)
                .arg(&first)
                .arg(&count)
                .arg(&mut self.mask)
                .launch(LaunchConfig {
                    grid_dim: ((count * TOPK as u32).div_ceil(128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        // This blocking mask read follows the previous consumer and the current router
        // on their owning stream. It retires previous use before stage/table overwrite.
        let mut mask = [0u32; MASK_WORDS + 1];
        stream.memcpy_dtoh(&self.mask, &mut mask[..])?;
        if mask[MASK_WORDS] != 0 {
            return Err(crate::ModelError::InvalidExpertRoute.into());
        }
        let want = mask[..MASK_WORDS]
            .iter()
            .enumerate()
            .fold(0u128, |all, (i, &word)| {
                all | (u128::from(word) << (i * 32))
            });
        if count > 8 {
            self.consume_prefetched(stream, layer)?;
        }
        let mut handled_hot_prefill = false;
        if let Some(hot) = self.hot.as_mut() {
            hot.tick += 1;
            hot.decay_if_needed();
            let mut in_hot = 0u128;
            for e in 0..NEXP {
                if (want & (1u128 << e)) != 0 {
                    if let Some(s) = hot.lookup[layer][e] {
                        let si = s as usize;
                        hot.freq[si] = hot.freq[si].saturating_add(1);
                        hot.last[si] = hot.tick;
                        in_hot |= 1u128 << e;
                    }
                }
            }
            let not_hot = want & !in_hot;
            if count <= 8 {
                // Decode / verify path: keep all active experts in the Mode B Zipf hot cache.
                let mut misses = 0u64;
                for e in 0..NEXP {
                    if (not_hot & (1u128 << e)) != 0 {
                        let victim = hot.pick_victim(layer, want);
                        let bytes = hot.upload_into_slot(stream, model, &bank, layer, e, victim)?;
                        self.traffic.bytes += bytes;
                        misses += 1;
                    }
                }
                let (hot_base_ptr, _hot_borrow) = hot.pool.device_ptr(stream);
                let hot_base = crate::driver::address(hot_base_ptr);
                let table: [ExpertAddress; NEXP] = std::array::from_fn(|e| {
                    if (want & (1u128 << e)) == 0 {
                        ExpertAddress { gu: 0, down: 0 }
                    } else {
                        let si = hot.lookup[layer][e].expect("expert uploaded into hot slot") as usize;
                        hot.slot_addrs(hot_base, si)
                    }
                });
                stream.memcpy_htod(&table[..], &mut self.table)?;
                self.traffic.calls += 1;
                self.traffic.hits += in_hot.count_ones() as u64;
                self.traffic.misses += misses;
                if self.traffic.calls % 2000 == 0 {
                    let tot = self.traffic.hits + self.traffic.misses;
                    let pct = if tot > 0 { 100.0 * self.traffic.hits as f64 / tot as f64 } else { 0.0 };
                    eprintln!(
                        "[expert-spill] Mode B hot cache: calls={} hit_rate={pct:.1}% (hits={} misses={} h2d={:.1} MiB)",
                        self.traffic.calls,
                        self.traffic.hits,
                        self.traffic.misses,
                        self.traffic.bytes as f64 / (1024.0 * 1024.0),
                    );
                }
                return Ok(&self.table);
            }
            // Prefill path (count > 8): serve hot hits from `hot.pool`, upload only `not_hot` to `self.stage`.
            // Opportunistically warm any still-empty slots during cold start without evicting hot decode slots.
            let mut stage_need = not_hot;
            for e in 0..NEXP {
                if (stage_need & (1u128 << e)) != 0 {
                    if let Some(free) = hot.owner.iter().position(Option::is_none) {
                        let bytes = hot.upload_into_slot(stream, model, &bank, layer, e, free)?;
                        self.traffic.bytes += bytes;
                        in_hot |= 1u128 << e;
                        stage_need &= !(1u128 << e);
                    } else {
                        break;
                    }
                }
            }
            let previous = if self.layer == Some(layer) { self.loaded } else { 0 };
            let missing = stage_need & !previous;
            let loaded = previous | stage_need;
            if stage_need != 0 && (self.layer != Some(layer) || missing != 0) {
                self.layer = None;
                self.loaded = 0;
                for stack in &bank.stacks {
                    stream.memset_zeros(&mut self.stage.slice_mut(stack.guard.clone()))?;
                    for experts in crate::device::expert_runs(missing) {
                        let start = stack.at + experts.start * stack.stride;
                        let end = stack.at + experts.end * stack.stride;
                        let src = model.weights[layer].packed_span(&model.g, bank.dense + start, end - start);
                        stream.memcpy_htod(src, &mut self.stage.slice_mut(start..end))?;
                        self.traffic.bytes += (end - start) as u64;
                    }
                }
                self.layer = Some(layer);
                self.loaded = loaded;
            }
            let (hot_base_ptr, _hot_borrow) = hot.pool.device_ptr(stream);
            let hot_base = crate::driver::address(hot_base_ptr);
            let (stage_base_ptr, _stage_borrow) = self.stage.device_ptr(stream);
            let stage_base = crate::driver::address(stage_base_ptr);
            let table: [ExpertAddress; NEXP] = std::array::from_fn(|e| {
                if (want & (1u128 << e)) == 0 {
                    ExpertAddress { gu: 0, down: 0 }
                } else if let Some(s) = hot.lookup[layer][e] {
                    hot.slot_addrs(hot_base, s as usize)
                } else {
                    ExpertAddress {
                        gu: stage_base + (bank.stacks[0].at + e * bank.stacks[0].stride) as u64,
                        down: stage_base + (bank.stacks[1].at + e * bank.stacks[1].stride) as u64,
                    }
                }
            });
            stream.memcpy_htod(&table[..], &mut self.table)?;
            self.traffic.calls += 1;
            self.traffic.hits += (in_hot | (stage_need & previous)).count_ones() as u64;
            self.traffic.misses += missing.count_ones() as u64;
            handled_hot_prefill = true;
        }
        if handled_hot_prefill {
            self.kick_prefetch_next(stream, model, layer)?;
            return Ok(&self.table);
        }
        let previous = if self.layer == Some(layer) {
            self.loaded
        } else {
            0
        };
        let missing = want & !previous;
        let loaded = previous | want;
        if self.layer != Some(layer) || missing != 0 {
            // On an interrupted upload conservatively invalidate the whole stage.
            self.layer = None;
            self.loaded = 0;
            for stack in &bank.stacks {
                stream.memset_zeros(&mut self.stage.slice_mut(stack.guard.clone()))?;
                for experts in crate::device::expert_runs(missing) {
                    let start = stack.at + experts.start * stack.stride;
                    let end = stack.at + experts.end * stack.stride;
                    let src =
                        model.weights[layer].packed_span(&model.g, bank.dense + start, end - start);
                    stream.memcpy_htod(src, &mut self.stage.slice_mut(start..end))?;
                    self.traffic.bytes += (end - start) as u64;
                }
            }
            let (base, _stage_borrow) = self.stage.device_ptr(stream);
            let table: [ExpertAddress; NEXP] = std::array::from_fn(|expert| {
                let addr = |stack: &Stack| {
                    if loaded & (1u128 << expert) == 0 {
                        0
                    } else {
                        crate::driver::address(base) + (stack.at + expert * stack.stride) as u64
                    }
                };
                ExpertAddress {
                    gu: addr(&bank.stacks[0]),
                    down: addr(&bank.stacks[1]),
                }
            });
            stream.memcpy_htod(&table[..], &mut self.table)?;
            self.layer = Some(layer);
            self.loaded = loaded;
        }
        self.traffic.calls += 1;
        self.traffic.hits += (want & previous).count_ones() as u64;
        self.traffic.misses += missing.count_ones() as u64;
        if count > 8 {
            self.kick_prefetch_next(stream, model, layer)?;
        }
        Ok(&self.table)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_counts_shared_stage_and_prioritizes_loop_layers() {
        // One cold bank alone has no net capacity benefit.
        assert_eq!(select_banks([5], 100, 104), None);
        let (cold, stage) = select_banks([10, 15, 20, 25, 30, 35, 40, 45], 100, 240).unwrap();
        assert!(!cold[6] && !cold[7]);
        let sizes = [10, 15, 20, 25, 30, 35, 40, 45];
        assert_eq!(
            stage,
            sizes
                .into_iter()
                .zip(cold)
                .filter_map(|(x, c)| c.then_some(x))
                .max()
                .unwrap()
        );
        assert!(
            100 + stage
                + sizes
                    .into_iter()
                    .zip(cold)
                    .filter_map(|(x, c)| (!c).then_some(x))
                    .sum::<usize>()
                <= 240
        );
        assert_eq!(
            select_banks([10, 20, 30], 100, 130),
            Some(([true, true, true], 30))
        );
    }

    #[test]
    #[ignore = "requires INK_TEST_IQ3_MODEL; CPU-only"]
    fn physical_spill_layout_matches_gguf() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let model = RuntimeModel::load_runtime(&std::env::var("INK_TEST_IQ3_MODEL")?)?;
        assert!(model.uses_packed_iq());
        let full: usize = model
            .weights
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != crate::model::EMBED_SET)
            .map(|(_, w)| w.size())
            .sum();
        assert!(Placement::plan(&model, full)?.is_none());
        for (layer, bound) in model.layers.iter().enumerate() {
            let weights = bound.experts.iq3().unwrap();
            let set = &model.weights[layer];
            let bank = Bank::bind(weights, set.size())?;
            for (suffix, stack) in ["gate_up", "down"].into_iter().zip(bank.stacks) {
                let name = format!("blk.{layer}.ffn_{suffix}_exps.weight");
                let tensor = model.g.opt(&name).unwrap();
                for expert in [0, 1, 127] {
                    let got = set.packed_span(
                        &model.g,
                        bank.dense + stack.at + expert * stack.stride,
                        stack.stride,
                    );
                    let source = tensor.file_off as usize + expert * stack.stride;
                    assert_eq!(got, model.g.span(source, stack.stride));
                }
                let mut guard = vec![0xff; stack.guard.len()];
                set.pack_range(&model.g, bank.dense + stack.guard.start, &mut guard);
                assert!(guard.iter().all(|&byte| byte == 0));
            }
        }
        // Budget deliberately constrains the CPU plan only, with no allocation.
        let budget = 8 * (1 << 30);
        let p = Placement::plan(&model, budget)?.unwrap();
        let cold: Vec<_> = p
            .banks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.as_ref().map(|_| i))
            .collect();
        assert!(cold.len() >= 2 && cold.iter().all(|i| !(LOOP_START..LOOP_END).contains(i)));
        let resident = full - p.banks.iter().flatten().map(|b| b.size).sum::<usize>();
        assert!(resident + p.stage_bytes + Spill::metadata_bytes() <= budget);
        eprintln!(
            "IQ3 full {full}, resident {resident}, stage {}, cold {cold:?}",
            p.stage_bytes
        );
        Ok(())
    }
}
