pub(crate) mod cold;
#[cfg(test)]
mod tests;

use super::{Device, DevicePage, Result, table_capacity};
use crate::model::abi::Argument;
use crate::cache::DedicatedBuffer;
use crate::driver::{Buffer, DevicePtr, DevicePtrMut};
use crate::model::{EXT, HD, N_SLOT, NH, NKV};
use crate::cache::paged_attention::PagedArgs;

pub(crate) const PAGE_ROWS: usize = 128;
pub(crate) const QUERY_GROUP: usize = 16;

pub(crate) fn far_pages(first_query: usize) -> usize {
    first_query.saturating_add(1).saturating_sub(EXT) / PAGE_ROWS
}

#[cfg(test)]
#[test]
fn recent_ring_covers_a_full_tile_past_256k() {
    let qw = super::super::super::paged_attention::MAX_QUERIES;
    for pos in (262_144 - PAGE_ROWS)..(262_144 + 2 * PAGE_ROWS) {
        let old = far_pages(pos) * PAGE_ROWS;
        assert!(old + EXT - 1 <= pos);
        assert!(pos + qw - old <= RECENT_ROWS);
        assert!((old % RECENT_ROWS) + PAGE_ROWS <= RECENT_ROWS);
    }
    assert!(far_pages(262_145) > 2_000);
}

#[cfg(any(test, feature = "rocm"))]
pub(crate) const RECENT_ROWS: usize = EXT + 2 * PAGE_ROWS;
// A legacy packed trial may write reserved suffix rows, but never expose them
// to eviction. A rejected summary is overwritten when its page really seals.
struct Trial {
    pos: usize,
    end: usize,
    slots: [bool; N_SLOT],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct RecentArgs {
    base: PagedArgs,
    states: [u32; 2],
    visit: u32,
}
const _: () = assert!(size_of::<RecentArgs>() == 712 && align_of::<RecentArgs>() == 4);
unsafe impl Argument for RecentArgs {}
impl RecentArgs {
    pub fn new(base: PagedArgs, states: usize, visit: usize) -> Self {
        Self { base, states: address(states), visit: visit as u32 }
    }
}

const SUMMARY_PAGE_BYTES: usize = NKV * 416;
const QUEST_SUMMARY_PAGE_BYTES: usize = NKV * 528;
const QUEST_SUMMARY_WORDS: usize = QUEST_SUMMARY_PAGE_BYTES / size_of::<u32>();
const WHT4_SUMMARY_PAGE_BYTES: usize = NKV * 1200;
const WHT4_SUMMARY_WORDS: usize = WHT4_SUMMARY_PAGE_BYTES / size_of::<u32>();
const KEXACT_SUMMARY_PAGE_BYTES: usize = NKV * 8592;
const KEXACT_SUMMARY_WORDS: usize = KEXACT_SUMMARY_PAGE_BYTES / size_of::<u32>();

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct SparseArgs {
    pub base: WhtArgs,
    summary: [u32; 2],
    work: [u32; 2],
    pins: [u32; 2],
    counters: [u32; 2],
    pub style: u32,
    pub far: u32,
    pub top: u32,
    words: u32,
    pub use_centroids: u32,
}
const _: () = assert!(size_of::<SparseArgs>() == 784 && align_of::<SparseArgs>() == 4);
// Pointers are serialized as two initialized words; owners live on the same stream.
unsafe impl Argument for SparseArgs {}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct CrossPassArgs {
    pub sparse: SparseArgs,
    pub votes: [u32; 2],
    pub mode: u32,
    pub min_votes: u32,
    pub groups: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<CrossPassArgs>() == 808 && align_of::<CrossPassArgs>() == 4);
unsafe impl Argument for CrossPassArgs {}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct OrMaskArgs {
    pub sparse: SparseArgs,
    pub extra_mask: [u32; 2],
    pub mask_words: u32,
    pub groups: u32,
}
const _: () = assert!(size_of::<OrMaskArgs>() == 800 && align_of::<OrMaskArgs>() == 4);
unsafe impl Argument for OrMaskArgs {}

const B1_MAX_TILES: usize = 64;
const B1_PAGES_PER_TILE: usize = 4;
const PARTIAL_WORDS: usize = NH * (HD + 2);
const B1_PARTIAL_WORDS: usize = B1_MAX_TILES * PARTIAL_WORDS;

pub(crate) fn fold_shape(pages: usize, rows: usize) -> (usize, usize) {
    assert!(pages > 0 && rows > 0);
    let width = if rows == 1 {
        B1_PAGES_PER_TILE.max(pages.div_ceil(B1_MAX_TILES))
    } else {
        pages
    };
    (width, pages.div_ceil(width))
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct FoldArgs {
    sparse: SparseArgs,
    table: [u32; 2],
    partial: [u32; 2],
    page_width: u32,
    tiles: u32,
    begin: u32,
    end: u32,
    emit: u32,
}
const _: () = assert!(size_of::<FoldArgs>() == 820 && align_of::<FoldArgs>() == 4);
// Matches the HIP struct; included buffers and the page owners live on the same stream.
unsafe impl Argument for FoldArgs {}

impl FoldArgs {
    pub fn new(
        base: WhtArgs,
        sparse: Option<SparseArgs>,
        table: usize,
        partial: usize,
        range: std::ops::Range<usize>,
        rows: usize,
        emit: bool,
    ) -> Self {
        let (page_width, tiles) = fold_shape(range.len(), rows);
        let sparse = sparse.unwrap_or(SparseArgs {
            base,
            summary: [0; 2],
            work: [0; 2],
            pins: [0; 2],
            counters: [0; 2],
            style: 0,
            far: 0,
            top: 0,
            words: 0,
            use_centroids: 1,
        });
        Self {
            sparse: SparseArgs { base, ..sparse },
            table: address(table),
            partial: address(partial),
            page_width: page_width as u32,
            tiles: tiles as u32,
            begin: range.start as u32,
            end: range.end as u32,
            emit: u32::from(emit),
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct FetchArgs {
    sparse: SparseArgs,
    target: [u32; 2],
    words: u32,
}
const _: () = assert!(size_of::<FetchArgs>() == 796 && align_of::<FetchArgs>() == 4);
// Initialized words; the output buffer remains owned through readback.
unsafe impl Argument for FetchArgs {}

impl FetchArgs {
    pub fn new(sparse: SparseArgs, target: usize, words: usize) -> Self {
        Self {
            sparse,
            target: address(target),
            words: words as u32,
        }
    }
}

fn address(p: usize) -> [u32; 2] {
    [p as u32, (p >> 32) as u32]
}

const SUMMARY_WORDS: usize = SUMMARY_PAGE_BYTES / size_of::<u32>();
const SELECT_GROUPS: usize = EXT.div_ceil(QUERY_GROUP);

fn allocation_pages(need: usize, capacity: usize) -> usize {
    assert!(need <= capacity);
    need.next_power_of_two().min(capacity)
}

fn summary_prefix(rows: usize) -> std::ops::Range<usize> {
    0..rows / PAGE_ROWS * SUMMARY_WORDS
}

struct ScratchLayout {
    work: usize,
    pins: usize,
}

impl ScratchLayout {
    fn new(pages: usize, has_anchors: bool) -> Self {
        let mask = pages.div_ceil(32);
        Self {
            work: NKV * SELECT_GROUPS * (pages + mask),
            pins: if has_anchors { mask } else { 0 },
        }
    }

    fn words(&self) -> usize {
        self.work + self.pins
    }

    fn pin_words(&self, pages: usize, anchors: &[usize]) -> Vec<u32> {
        let mut mask = vec![0; self.pins];
        for &page in anchors.iter().take_while(|&&page| page < pages) {
            mask[page / 32] |= 1 << (page % 32);
        }
        mask
    }
}

struct Scratch {
    buffer: DedicatedBuffer<u32>,
    pages: usize,
    layout: ScratchLayout,
}

/// Entropy + attractor-triggered dynamic decode_top broadening (`INK_ADAPTIVE_TOP=1`).
struct AdaptiveBroaden {
    ladder: Vec<usize>,
    rung: usize,
    h_ema: f32,
    m_ema: f32,
    init: bool,
    cooldown: u32,
    calm_streak: u32,
    last_far: usize,
    updates: u64,
}

impl AdaptiveBroaden {
    fn from_options(base_top: usize, sparse: &inkspren_core::runtime::SparseOptions) -> Option<Self> {
        if !sparse.wht_adaptive_top {
            return None;
        }
        let max_top = sparse.wht_adaptive_max_top.clamp(base_top.max(24), 512);
        let mut ladder = vec![base_top.min(max_top)];
        for &r in &[64usize, 128, 256, max_top] {
            if r > *ladder.last().unwrap() && r <= max_top {
                ladder.push(r);
            }
        }
        eprintln!(
            "[adaptive-top] enabled: ladder={ladder:?} (H_ema>0.18 | m_ema<8.5 | max_hist>0.85 -> widen)"
        );
        Some(Self {
            ladder,
            rung: 0,
            h_ema: 0.0,
            m_ema: 12.0,
            init: false,
            cooldown: 0,
            calm_streak: 0,
            last_far: 0,
            updates: 0,
        })
    }

    fn current_top(&self, far_pages: usize) -> usize {
        if !self.init && far_pages >= 512 && self.ladder.len() > 1 {
            // Long context (>=64k): start decode at rung 1 (64 pages) so gen=0..8
            // doesn't start blind before the first entropy sample arrives.
            return self.ladder[1];
        }
        self.ladder[self.rung]
    }

    fn max_top(&self) -> usize {
        *self.ladder.last().unwrap_or(&128)
    }

    fn update(&mut self, entropy: f32, margin: f32, max_cos_hist: f32, far_pages: usize) {
        if far_pages < self.last_far {
            // New request with smaller context: reset state
            self.rung = 0;
            self.init = false;
            self.cooldown = 0;
            self.calm_streak = 0;
            self.updates = 0;
        }
        self.last_far = far_pages;
        if !self.init {
            self.h_ema = entropy;
            self.m_ema = margin;
            if far_pages >= 512 && self.ladder.len() > 1 {
                self.rung = 1;
            }
            self.init = true;
        } else {
            self.h_ema = 0.65 * self.h_ema + 0.35 * entropy;
            self.m_ema = 0.65 * self.m_ema + 0.35 * margin;
        }
        self.updates += 1;
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
        let uncertain = self.h_ema > 0.18 || self.m_ema < 8.5;
        let looping = max_cos_hist > 0.85;
        let calm = self.h_ema < 0.08 && self.m_ema > 10.5 && max_cos_hist < 0.78;
        if (uncertain || looping) && self.cooldown == 0 && self.rung + 1 < self.ladder.len() {
            let old = self.ladder[self.rung];
            self.rung += 1;
            let new = self.ladder[self.rung];
            self.cooldown = 2;
            self.calm_streak = 0;
            eprintln!(
                "[adaptive-top] upd={} far={} H_ema={:.3} m_ema={:.2} hist={:.3} ({}) -> decode_top {} -> {}",
                self.updates,
                far_pages,
                self.h_ema,
                self.m_ema,
                max_cos_hist,
                if looping { "loop" } else { "uncertain" },
                old,
                new
            );
        } else if calm {
            self.calm_streak += 1;
            if self.calm_streak >= 4 && self.rung > 0 {
                let old = self.ladder[self.rung];
                self.rung -= 1;
                let new = self.ladder[self.rung];
                self.calm_streak = 0;
                eprintln!(
                    "[adaptive-top] upd={} far={} H_ema={:.3} m_ema={:.2} hist={:.3} (calm) -> decode_top {} -> {}",
                    self.updates,
                    far_pages,
                    self.h_ema,
                    self.m_ema,
                    max_cos_hist,
                    old,
                    new
                );
            }
        } else {
            self.calm_streak = 0;
        }
    }
}

pub(crate) struct Selection {
    top: usize,
    decode_top: Option<usize>,
    adaptive: Option<AdaptiveBroaden>,
    style: u32,
    use_centroids: u32,
    capacity: usize,
    anchors: Box<[usize]>,
    pub(crate) cross_pass_min_votes: u32,
    cross_pass_votes: Option<Buffer<u32>>,
    summaries: [Option<DedicatedBuffer<u32>>; N_SLOT],
    scratch: Option<Scratch>,
}

impl Selection {
    pub fn new(
        device: &Device,
        top: Option<usize>,
        limit: usize,
        anchors: &[usize],
    ) -> Result<Self> {
        let capacity = limit.div_ceil(PAGE_ROWS);
        if !(1..=super::super::super::MAX_POSITION_ROWS).contains(&limit)
            || top.is_some_and(|k| k > 128 || anchors.len() > k)
        {
            return Err(crate::CacheError::WhtInvalidConfig.into());
        }
        let mut anchors = anchors.to_vec();
        anchors.sort_unstable();
        if anchors.last().is_some_and(|&page| page >= capacity)
            || anchors.windows(2).any(|pages| pages[0] == pages[1])
        {
            return Err(crate::CacheError::WhtInvalidAnchor.into());
        }
        let sparse = &device.sparse;
        let style = match sparse.wht_style {
            inkspren_core::runtime::WhtStyle::Wht2 => 1u32,
            inkspren_core::runtime::WhtStyle::Quest => {
                eprintln!("[wht] summary style=quest (int8 min/max bounds, 528 B/head-page)");
                2u32
            }
            inkspren_core::runtime::WhtStyle::Wht4 => {
                eprintln!("[wht] summary style=wht4 (16x8-tok 4-bit subblocks, 1200 B/head-page)");
                4u32
            }
            inkspren_core::runtime::WhtStyle::Kexact => {
                eprintln!("[wht] summary style=kexact (GPU K-only exact KV4 scorer, 8592 B/head-page)");
                6u32
            }
        };
        let decode_top = sparse.wht_decode_top.map(|v| {
            let clamped = v.clamp(1, 128);
            eprintln!("[wht] decode-only top={clamped} pages ({} tokens)", clamped * 128);
            clamped
        });
        let cross_pass_min_votes = sparse.wht_cross_pass_pin;
        if cross_pass_min_votes > 0 {
            eprintln!("[wht] cross-pass consensus page pinning enabled: min_votes={cross_pass_min_votes}");
        }
        let use_centroids_bit = if sparse.wht_centroid {
            1u32
        } else {
            eprintln!("[wht] far-page centroid folding DISABLED (wht_centroid=false)");
            0u32
        };
        let stratify_buckets = sparse.wht_stratify.min(64);
        if stratify_buckets > 0 {
            eprintln!(
                "[wht] additive chronological stratification ENABLED: +{stratify_buckets} time-bucket top-1 pages (wht_stratify={stratify_buckets})"
            );
        }
        let use_centroids = use_centroids_bit | (stratify_buckets << 8);
        let base_top_val = decode_top.unwrap_or_else(|| top.unwrap_or(capacity));
        let adaptive = AdaptiveBroaden::from_options(base_top_val, sparse);
        Ok(Self {
            top: top.unwrap_or(capacity),
            decode_top,
            adaptive,
            style,
            use_centroids,
            capacity,
            anchors: anchors.into_boxed_slice(),
            cross_pass_min_votes,
            cross_pass_votes: None,
            summaries: std::array::from_fn(|_| None),
            scratch: None,
        })
    }

    pub(crate) fn current_top(&self, is_decode: bool, far_pages: usize) -> usize {
        if is_decode {
            if let Some(ad) = &self.adaptive {
                return ad.current_top(far_pages);
            }
            if let Some(dt) = self.decode_top {
                return dt;
            }
        }
        self.top
    }

    pub(crate) fn update_adaptive_top(
        &mut self,
        entropy: f32,
        margin: f32,
        max_cos_hist: f32,
        far_pages: usize,
    ) {
        if let Some(ad) = self.adaptive.as_mut() {
            ad.update(entropy, margin, max_cos_hist, far_pages);
        }
    }

    pub fn prepare_cross_pass(
        &mut self,
        device: &Device,
        slot: usize,
        far: usize,
    ) -> Result<Option<([u32; 2], u32, u32)>> {
        if self.cross_pass_min_votes == 0 || far == 0 {
            return Ok(None);
        }
        let mode = match slot {
            5 => 0,                           // prelude: reset & record
            11 | 17 | 29 | 35 | 41 | 47 => 1, // loop passes 1-3: pin-if-hot + accumulate
            23 => 2,                          // coda: pin-if-hot
            _ => return Ok(None),
        };
        if self.cross_pass_votes.as_ref().is_none_or(|b| b.len() < far) {
            let cap = far.next_power_of_two().max(1024);
            let next = device.stream.alloc_zeros::<u32>(cap)?;
            device.stream.synchronize()?;
            self.cross_pass_votes = Some(next);
        }
        let buf = self.cross_pass_votes.as_mut().unwrap();
        let (ptr, _guard) = buf.device_ptr_mut(&device.stream);
        Ok(Some((address(ptr as usize), mode, self.cross_pass_min_votes)))
    }

    fn summary_words(&self) -> usize {
        match self.style {
            2 => QUEST_SUMMARY_WORDS,
            4 => WHT4_SUMMARY_WORDS,
            6 => KEXACT_SUMMARY_WORDS,
            _ => SUMMARY_WORDS,
        }
    }

    fn bytes(&self) -> usize {
        self.scratch
            .as_ref()
            .map_or(0, |s| s.buffer.buffer().num_bytes())
            + self
                .summaries
                .iter()
                .flatten()
                .map(|b| b.buffer().num_bytes())
                .sum::<usize>()
    }

    fn allocate(
        device: &Device,
        words: usize,
        error: &'static str,
    ) -> Result<DedicatedBuffer<u32>> {
        Ok(DedicatedBuffer::allocate_words(&device.stream, words)?
            .ok_or(crate::CacheError::AllocationFailed { buffer: error })?)
    }

    fn scratch_growth(&self, end: usize) -> Option<usize> {
        let logical = end.div_ceil(PAGE_ROWS);
        (self.top > 0
            && logical > self.top
            && self.scratch.as_ref().is_none_or(|s| s.pages < logical))
        .then(|| allocation_pages(logical, self.capacity))
    }

    fn summary_growth(&self, slot: usize, end: usize) -> usize {
        let complete = end / PAGE_ROWS;
        let sw = self.summary_words();
        if complete == 0
            || self.summaries[slot]
                .as_ref()
                .is_some_and(|a| a.buffer().len() >= complete * sw)
        {
            0
        } else {
            let pages = if self.style == 6 {
                complete.next_multiple_of(256).min(self.capacity)
            } else {
                allocation_pages(complete, self.capacity)
            };
            pages * sw
        }
    }

    fn scratch_growth_bytes(&self, end: usize) -> usize {
        self.scratch_growth(end).map_or(0, |pages| {
            ScratchLayout::new(pages, true).words() * size_of::<u32>()
        })
    }

    fn grow(
        &mut self,
        device: &Device,
        mut occupied: usize,
        slot: usize,
        previous_rows: usize,
        end: usize,
    ) -> Result<()> {
        let logical = end.div_ceil(PAGE_ROWS);
        assert!(logical <= self.capacity);
        if let Some(pages) = self.scratch_growth(end) {
            let layout = ScratchLayout::new(pages, true);
            let bytes = layout.words() * size_of::<u32>();
            device.check_required_kv(occupied, bytes)?;
            let mut buffer =
                Self::allocate(device, layout.words(), "WHT selector allocation failed")?;
            if layout.pins != 0 {
                let mask = layout.pin_words(pages, &self.anchors);
                let uploaded = device
                    .stream
                    .memcpy_htod(&mask, &mut buffer.buffer_mut().slice_mut(layout.work..));
                let drained = device.stream.synchronize();
                uploaded?;
                drained?;
            } else if self.scratch.is_some() {
                device.stream.synchronize()?;
            }
            if let Some(old) = self.scratch.replace(Scratch {
                buffer,
                pages,
                layout,
            }) {
                occupied -= old.buffer.buffer().num_bytes();
                old.buffer.retire()?;
            }
            occupied += bytes;
        }

        let bound = self.summary_growth(slot, end);
        if bound == 0 {
            return Ok(());
        }
        let sw = self.summary_words();
        let owner = &mut self.summaries[slot];
        device.check_required_kv(occupied, bound * size_of::<u32>())?;
        let mut next = Self::allocate(device, bound, "WHT summary allocation failed")?;
        if let Some(old) = owner.as_ref() {
            let prefix = 0..previous_rows / PAGE_ROWS * sw;
            let copied = if prefix.is_empty() {
                Ok(())
            } else {
                device.stream.memcpy_dtod(
                    &old.buffer().slice(prefix.clone()),
                    &mut next.buffer_mut().slice_mut(prefix),
                )
            };
            let drained = device.stream.synchronize();
            copied?;
            drained?;
        }
        if let Some(old) = owner.replace(next) {
            old.retire()?;
        }
        Ok(())
    }

    pub fn dispatch<T>(
        &mut self,
        device: &mut Device,
        slot: usize,
        first: usize,
        rows: usize,
        base: WhtArgs,
        issue: impl FnOnce(&mut Device, SparseArgs) -> Result<T>,
    ) -> Result<T> {
        let far = far_pages(first);
        let stream = device.stream.clone();
        let (summary, sw) = self.summaries[slot].as_mut().map_or((0, None), |owner| {
            let (ptr, guard) = owner.buffer_mut().device_ptr_mut(&stream);
            (ptr as usize, Some(guard))
        });
        let base_top = if rows <= 8 {
            if let Some(ad) = &self.adaptive {
                ad.current_top(far)
            } else {
                self.decode_top.unwrap_or(self.top)
            }
        } else {
            self.top
        };
        let top_cap = self.adaptive.as_ref().map_or(128, |ad| ad.max_top());
        let effective_top = base_top.min(top_cap);
        let (work, pins, ww) = if effective_top > 0 && effective_top < far {
            let scratch = self
                .scratch
                .as_mut()
                .expect("reserved sparse selector scratch");
            assert!(far <= scratch.pages);
            let (ptr, guard) = scratch.buffer.buffer_mut().device_ptr_mut(&stream);
            let work = ptr as usize;
            let pins = if scratch.layout.pins == 0 || self.anchors.is_empty() {
                0
            } else {
                work + scratch.layout.work * size_of::<u32>()
            };
            (work, pins, Some(guard))
        } else {
            (0, 0, None)
        };
        let args = SparseArgs {
            base,
            summary: address(summary),
            work: address(work),
            pins: address(pins),
            counters: [0, 0],
            style: self.style,
            far: far as u32,
            top: effective_top as u32,
            words: far.div_ceil(32) as u32,
            use_centroids: self.use_centroids,
        };
        let result = issue(device, args);
        drop((sw, ww));
        result
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Mode {
    #[cfg(test)]
    K3V2 = 3,
    Kv4 = 4,
}

impl Mode {
    pub(crate) const fn page_bytes(self) -> usize {
        (match self {
            #[cfg(test)]
            Self::K3V2 => 84,
            Self::Kv4 => 132,
        }) * NKV
            * PAGE_ROWS
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct WhtArgs {
    pub chunk: PagedArgs,
    pub visit: u32,
    pub mode: Mode,
    pub page_start: u32,
    pub valid_rows: u32,
    pub first_row: u32,
    pub row_count: u32,
    pub dc_mean: [u32; 2],
}
const _: () = assert!(size_of::<WhtArgs>() == 732 && align_of::<WhtArgs>() == 4);
// The layout consists of initialized 32-bit words and contains no pointers.
unsafe impl Argument for WhtArgs {}

pub(crate) enum Page {
    Device(DevicePage),
    Backed(cold::Location),
}

#[derive(Default)]
pub(crate) struct Visit {
    pub(crate) rows: usize,
    pub(crate) pages: Vec<Page>,
    pub(crate) first_device: usize,
    pub(crate) table: Option<Buffer<u64>>,
    pub(crate) dc_mean: Option<Buffer<f32>>,
}

pub(crate) struct Recent {
    pub states: Buffer<f32>,
    scratch: DevicePage,
}

impl Drop for Recent {
    fn drop(&mut self) {
        crate::cache::fence_for_drop(self.scratch.buffer().stream());
    }
}

pub(crate) struct Pool {
    pub(crate) mode: Mode,
    pub(crate) visits: [Visit; N_SLOT],
    pages: usize,
    pub partial: Option<Buffer<f32>>,
    pub selection: Option<Selection>,
    pub cold: cold::Cold,
    pub fetch: Option<Buffer<u32>>,
    pub recent: Option<Recent>,
    pub(crate) salsa_oracle: Option<crate::salsa_oracle::SalsaOracle>,
    dc_mean_enabled: bool,
    payload_cap: Option<usize>,
    trial: Option<Trial>,
}

impl Pool {
    pub fn new(
        mode: Mode,
        limit: usize,
        visits: usize,
        payload_cap: Option<usize>,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) -> Result<Self> {
        let bytes =
            u64::try_from(limit.div_ceil(PAGE_ROWS))? * visits as u64 * mode.page_bytes() as u64;
        let cold_reserve = sparse
            .wht_cold_cache_pages
            .map_or(4096, |v| v.clamp(64, 32768));
        let dc_mean_enabled = sparse.wht_dc_mean;
        if dc_mean_enabled {
            eprintln!("[wht] DC key mean subtraction ENABLED (wht_dc_mean=true)");
        }
        Ok(Self {
            mode,
            visits: std::array::from_fn(|_| Visit::default()),
            pages: 0,
            partial: None,
            selection: None,
            cold: cold::Cold::new(
                cold::Backing::new(mode.page_bytes(), bytes, bytes, None),
                sparse.wht_cold_async_dma,
            )
            .with_cache_reserve(cold_reserve),
            fetch: None,
            recent: None,
            salsa_oracle: if mode == Mode::Kv4 {
                crate::salsa_oracle::SalsaOracle::from_options(sparse)
            } else {
                None
            },
            dc_mean_enabled,
            payload_cap,
            trial: None,
        })
    }

    pub(crate) fn set_selection(
        &mut self,
        selection: Selection,
        sparse: &inkspren_core::runtime::SparseOptions,
    ) {
        if self.mode == Mode::Kv4 && selection.style == 6 && sparse.wht_v_only_cache {
            self.cold.enable_v_only(sparse.wht_cold_cache_pages.is_none());
        }
        self.selection = Some(selection);
    }

    pub(crate) fn dc_mean_addr(&self, device: &Device, slot: usize) -> [u32; 2] {
        match &self.visits[slot].dc_mean {
            Some(buf) => {
                let (ptr, _guard) = buf.device_ptr(&device.stream);
                address(ptr as usize)
            }
            None => [0, 0],
        }
    }

    /// When WHT starts directly at pos == 0 (no dense->paged migration), allocate the
    /// per-visit DC mean buffer on chunk 0 and return `Some(addr)` so the scheduler can
    /// populate it from the prepared arena before `k_wht_query` / `k_wht_append_chunk`.
    pub(crate) fn ensure_dc_mean_buf(
        &mut self,
        device: &Device,
        slot: usize,
    ) -> Result<Option<[u32; 2]>> {
        if !self.dc_mean_enabled || self.visits[slot].dc_mean.is_some() {
            return Ok(None);
        }
        let buf: Buffer<f32> = device.stream.alloc_zeros(NKV * HD)?;
        let addr = {
            let (ptr, _guard) = buf.device_ptr(&device.stream);
            address(ptr as usize)
        };
        self.visits[slot].dc_mean = Some(buf);
        Ok(Some(addr))
    }

    pub fn bytes(&self) -> usize {
        self.pages * self.mode.page_bytes()
    }

    pub fn allocation(&self) -> usize {
        self.bytes()
            + self.selection.as_ref().map_or(0, Selection::bytes)
            + self.partial.as_ref().map_or(0, Buffer::num_bytes)
            + self.fetch.as_ref().map_or(0, Buffer::num_bytes)
            + self.cold.workspace()[0]
            + self.recent.as_ref().map_or(0, |recent| {
                recent.states.num_bytes() + recent.scratch.buffer().num_bytes()
            })
            + self
                .visits
                .iter()
                .filter_map(|v| v.table.as_ref())
                .map(Buffer::num_bytes)
                .sum::<usize>()
            + self
                .visits
                .iter()
                .filter_map(|v| v.dc_mean.as_ref())
                .map(Buffer::num_bytes)
                .sum::<usize>()
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn enable_recent(&mut self, device: &Device, overhead: usize) -> Result<()> {
        let words = super::super::super::paged_attention::MAX_QUERIES * PARTIAL_WORDS;
        let bytes = self.mode.page_bytes();
        let base = words * size_of::<f32>() + bytes;
        device.check_required_kv(overhead, base + self.cold.staging_pending_bytes())?;
        device.check_live_packed_growth(overhead, 0, base)?;
        let scratch = DevicePage::allocate_words(&device.stream, bytes / size_of::<u16>())?
            .ok_or(crate::CacheError::AllocationFailed { buffer: "WHT conversion page" })?;
        self.recent = Some(Recent { states: device.stream.alloc_zeros(words)?, scratch });
        Ok(())
    }

    #[cfg(all(test, feature = "rocm"))]
    pub(crate) fn restrict_backing(&mut self, ram: Option<u64>, file: Option<u64>) {
        self.cold.restrict_backing(ram, file);
    }

    // Imported pages are complete. Packed history ends on a page boundary;
    // the unchanged recent ring (FP16 or KV8) owns everything after it.
    pub(crate) fn import_until(
        &mut self, device: &Device, overhead: usize, slot: usize,
        [k, v, cap]: [usize; 3], pos: usize, encoding: super::super::Encoding, migrating: bool,
    ) -> Result<()> {
        let previous = self.visits[slot].rows;
        let count = far_pages(pos);
        let end = count * PAGE_ROWS;
        assert!(previous <= end);
        if previous == end { return Ok(()); }
        let occupied = overhead + self.allocation();
        #[cfg(feature = "rocm")]
        let selection = self.selection.as_ref().expect("recent mode needs selection");
        #[cfg(feature = "rocm")]
        device.check_live_packed_growth(
            occupied,
            self.backing_bytes().into_iter().sum::<u64>() as usize + self.cold.workspace()[1],
            ((end - previous) / PAGE_ROWS) * self.mode.page_bytes()
                + 2 * self.cold.staging_pending_bytes()
                + selection.scratch_growth_bytes(end)
                + selection.summary_growth(slot, end) * size_of::<u32>()
                + self.page_growth(slot, end)?.1 * size_of::<u64>()
                + self.fetch_growth(end)? * size_of::<u32>()
                + self.next_partial_bytes(end),
        )?;
        self.selection.as_mut().unwrap().grow(device, occupied, slot, previous, end)?;
        let words = count.div_ceil(32);
        if words != 0 && self.fetch.as_ref().is_none_or(|f| f.len() < words) {
            let len = table_capacity(words)?;
            device.check_required_kv(overhead + self.allocation(), len * size_of::<u32>())?;
            self.fetch = Some(device.stream.alloc_zeros(len)?);
        }
        self.reserve_decode_partial(device, overhead, end)?;
        let vw = encoding.vector_words();
        let stride = cap * vw;
        if self.dc_mean_enabled && previous == 0 && self.visits[slot].dc_mean.is_none() {
            let mut buf: Buffer<f32> = device.stream.alloc_zeros(NKV * HD)?;
            device.compute_wht_dc_mean(&mut buf, [k, stride], end.min(2048), encoding.is_kv8())?;
            self.visits[slot].dc_mean = Some(buf);
        }
        let dc_mean_addr = match &self.visits[slot].dc_mean {
            Some(buf) => {
                let (ptr, _guard) = buf.device_ptr(&device.stream);
                ptr as u64
            }
            None => 0u64,
        };
        for index in previous / PAGE_ROWS..count {
            let physical = index * PAGE_ROWS % cap;
            assert!(physical + PAGE_ROWS <= cap);
            let charge = overhead + self.allocation();
            let mut resident = None;
            if !migrating {
                // Keep optional resident pages from eating the compositor + cold-cache + next-32k
                // KExact slack that `try_wide_prefill` / `wht_wide_under_pressure` rely on.
                const WIDE_PAGE_RESERVE: usize = (256 + 192) * 1024 * 1024;
                let reserve = if device.has_wide_prefill() {
                    self.cold.staging_pending_bytes()
                        + self.cold.cache_reserve_bytes()
                        + WIDE_PAGE_RESERVE
                } else {
                    self.headroom_reserve()
                };
                let free = device.pager_headroom(charge, reserve)?.available();
                let (_, len) = self.page_growth(slot, end)?;
                if self.payload_room(free.saturating_sub(len * size_of::<u64>())) > 0 {
                    resident = DevicePage::allocate_words(&device.stream, self.mode.page_bytes() / size_of::<u16>())?;
                }
                if resident.is_none() {
                    resident = self.evict(device, overhead)?;
                }
                if resident.is_some() && len != 0 {
                    device.check_required_kv(overhead + self.allocation(), len * size_of::<u64>() + self.mode.page_bytes())?;
                    let mut next = device.stream.alloc_zeros(len)?;
                    let visit = &mut self.visits[slot];
                    if let Some(previous) = &visit.table {
                        device.stream.memcpy_dtod(previous, &mut next.slice_mut(..previous.len()))?;
                    }
                    visit.table = Some(next);
                }
            }
            let charge = overhead + self.allocation();
            let scratch = &mut self.recent.as_mut().unwrap().scratch;
            let owner = resident.as_mut().unwrap_or(scratch);
            let sel = self.selection.as_mut().unwrap();
            let sel_style = sel.style;
            let summary = sel.summaries[slot].as_mut().unwrap();
            device.import_wht_page(owner.buffer_mut(), summary.buffer_mut(), slot,
                                   [k + physical * vw, v + physical * vw, stride], index,
                                   encoding.is_kv8(), dc_mean_addr, sel_style)?;
            let visit = &mut self.visits[slot];
            let page = if let Some(owner) = resident {
                device.publish_page_encoding(owner.buffer(), visit.table.as_mut().unwrap(), index, false)?;
                self.pages += 1;
                Page::Device(owner)
            } else {
                let oracle = self.salsa_oracle.as_ref();
                let location = self.cold.spill(
                    &device.stream,
                    scratch.buffer(),
                    |bytes| device.check_required_kv(charge, bytes),
                    |payload| {
                        if let Some(o) = oracle {
                            o.ingest_kv4_page(slot, index, payload);
                        }
                    },
                )?;
                assert_eq!(visit.first_device, index);
                visit.first_device += 1;
                Page::Backed(location)
            };
            visit.pages.push(page);
            visit.rows += PAGE_ROWS;
        }
        Ok(())
    }

    pub fn reserve_decode_partial(
        &mut self,
        device: &Device,
        overhead: usize,
        end: usize,
    ) -> Result<()> {
        if self.partial.is_none() && fold_shape(end.div_ceil(PAGE_ROWS), 1).1 > 1 {
            device.check_required_kv(
                overhead + self.allocation(),
                B1_PARTIAL_WORDS * size_of::<f32>(),
            )?;
            self.partial = Some(device.stream.alloc_zeros(B1_PARTIAL_WORDS)?);
        }
        Ok(())
    }

    #[cfg(feature = "serve")]
    pub(crate) fn serving_memory(&self) -> (usize, usize, usize, usize) {
        let [ram, disk] = self.backing_bytes();
        let rows = self.visits.iter().map(|visit| visit.rows).sum();
        (self.bytes(), ram as usize, disk as usize, rows)
    }

    #[cfg(feature = "serve")]
    pub(crate) fn host_workspace(&self) -> usize {
        self.cold.workspace()[1]
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn serving_backing_bytes(&self) -> usize {
        self.backing_bytes().into_iter().sum::<u64>() as usize + self.cold.workspace()[1]
    }

    pub fn backing_bytes(&self) -> [u64; 2] {
        self.cold.bytes()
    }

    fn page_growth(&self, slot: usize, end: usize) -> Result<(usize, usize)> {
        let visit = &self.visits[slot];
        let logical = end.div_ceil(PAGE_ROWS);
        let count = logical.saturating_sub(visit.pages.len());
        let table = if visit.table.as_ref().is_none_or(|t| t.len() < logical) {
            table_capacity(logical)?
        } else {
            0
        };
        Ok((count, table))
    }

    fn eviction_slot(&self) -> Option<usize> {
        self.visits
            .iter()
            .enumerate()
            .filter(|(slot, visit)| {
                let rows = self.trial.as_ref().filter(|t| t.slots[*slot])
                    .map_or(visit.rows, |t| t.pos);
                let sealed = if self.recent.is_some() { rows / PAGE_ROWS } else { far_pages(rows) };
                visit.first_device < sealed
            })
            .min_by_key(|(_, visit)| visit.first_device)
            .map(|(slot, _)| slot)
    }

    fn evict(&mut self, device: &Device, overhead: usize) -> Result<Option<DevicePage>> {
        let Some(slot) = self.eviction_slot() else {
            return Ok(None);
        };
        let charge = overhead + self.allocation();
        let visit = &mut self.visits[slot];
        let entry = &mut visit.pages[visit.first_device];
        let Page::Device(owner) = entry else {
            unreachable!("hot range starts here")
        };
        let page_id = visit.first_device;
        let oracle = self.salsa_oracle.as_ref();
        let location = self.cold.spill(
            &device.stream,
            owner.buffer(),
            |bytes| device.check_required_kv(charge, bytes),
            |payload| {
                if let Some(o) = oracle {
                    o.ingest_kv4_page(slot, page_id, payload);
                }
            },
        )?;
        let Page::Device(owner) = std::mem::replace(entry, Page::Backed(location)) else {
            unreachable!()
        };
        self.pages -= 1;
        visit.first_device += 1;
        Ok(Some(owner))
    }

    fn payload_room(&self, available: usize) -> usize {
        let bytes = self.payload_cap.map_or(available, |cap| {
            available.min(cap.saturating_sub(self.bytes()))
        });
        bytes / self.mode.page_bytes()
    }

    fn headroom_reserve(&self) -> usize {
        self.cold.staging_pending_bytes()
            + self
                .cold
                .proportional_cache_reserve_bytes(self.pages, self.payload_cap)
    }

    pub fn can_reserve_prefill(
        &self,
        device: &Device,
        overhead: usize,
        slots: impl Iterator<Item = usize>,
        end: usize,
        next: usize,
    ) -> Result<bool> {
        // Wide scratch is optional. Admit it only after reserving a fully resident
        // prefill; otherwise let real chunk boundaries seal pages before recycling.
        if self.trial.is_some() || self.cold.bytes() != [0, 0] {
            return Ok(false);
        }
        let mut payload = 0;
        let mut workspace =
            self.next_partial_bytes(next) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            workspace += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            let (count, table) = self.page_growth(slot, end)?;
            payload += count;
            workspace += table * size_of::<u64>();
            workspace += self
                .selection
                .as_ref()
                .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        let free = device
            .pager_headroom(
                overhead + self.allocation(),
                self.headroom_reserve(),
            )?
            .available();
        Ok(workspace <= free && payload <= self.payload_room(free - workspace))
    }

    /// Physical VRAM reserve required for KV metadata, cold staging/cache, and a minimal
    /// unsealed working window when running wide prefill over a spilling prompt.
    pub fn spilling_prefill_reserve_bytes(
        &self,
        slots: impl Iterator<Item = usize>,
        end: usize,
        next: usize,
    ) -> Result<Option<usize>> {
        if self.trial.is_some() {
            return Ok(None);
        }
        let mut workspace =
            self.next_partial_bytes(next) + self.fetch_growth(end)? * size_of::<u32>();
        if let Some(selection) = &self.selection {
            workspace += selection.scratch_growth_bytes(end);
        }
        for slot in slots {
            let (_, table) = self.page_growth(slot, end)?;
            workspace += table * size_of::<u64>();
            workspace += self
                .selection
                .as_ref()
                .map_or(0, |s| s.summary_growth(slot, end) * size_of::<u32>());
        }
        let min_working = (128 * self.mode.page_bytes()).saturating_sub(self.bytes());
        let reserve = workspace
            + self.cold.staging_pending_bytes()
            + self.cold.cache_reserve_bytes()
            + min_working;
        Ok(Some(reserve))
    }

    fn fetch_growth(&self, end: usize) -> Result<usize> {
        // Bound union capacity by occupied rows, including a prefix that may be evicted now.
        let words = far_pages(end).div_ceil(32);
        if self.selection.is_some()
            && words != 0
            && self.fetch.as_ref().is_none_or(|f| f.len() < words)
        {
            table_capacity(words)
        } else {
            Ok(0)
        }
    }

    fn next_partial_bytes(&self, end: usize) -> usize {
        if self.partial.is_none() && end.div_ceil(PAGE_ROWS) > B1_PAGES_PER_TILE {
            B1_PARTIAL_WORDS * size_of::<f32>()
        } else {
            0
        }
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn begin_trial(
        &mut self,
        device: &Device,
        overhead: usize,
        slots: impl Iterator<Item = usize>,
        pos: usize,
        rows: usize,
    ) -> Result<()> {
        assert!(self.trial.is_none() && self.recent.is_none());
        assert!((1..=crate::schedule::verify_graph::WIDTH).contains(&rows));
        let end = pos + rows;
        let mut trial = Trial { pos, end, slots: [false; N_SLOT] };
        for slot in slots {
            assert_eq!(self.visits[slot].rows, pos);
            self.reserve(device, overhead, slot, end)?;
            trial.slots[slot] = true;
        }
        self.trial = Some(trial);
        Ok(())
    }

    #[cfg(all(feature = "rocm", feature = "iq3"))]
    pub(crate) fn finish_trial(&mut self, keep: usize) {
        let trial = self.trial.take().expect("active packed trial");
        assert!(keep <= trial.end - trial.pos);
        for (slot, visit) in self.visits.iter_mut().enumerate() {
            if trial.slots[slot] {
                assert!(visit.rows <= trial.end && trial.pos + keep <= visit.rows);
                visit.rows = trial.pos + keep;
            }
        }
    }

    pub fn reserve(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<()> {
        if let Some(trial) = &self.trial {
            assert!(trial.slots[slot] && end <= trial.end);
            assert!(end.div_ceil(PAGE_ROWS) <= self.visits[slot].pages.len());
        } else {
            assert!(self.reserve_pages(device, overhead, slot, end, true)?);
        }
        Ok(())
    }

    pub fn reserve_prefill(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
    ) -> Result<bool> {
        self.reserve_pages(device, overhead, slot, end, false)
    }

    fn reserve_pages(
        &mut self,
        device: &Device,
        overhead: usize,
        slot: usize,
        end: usize,
        spill: bool,
    ) -> Result<bool> {
        let previous = self.visits[slot].rows;
        let (count, table_len) = self.page_growth(slot, end)?;
        let partial = if end - previous == 1 {
            self.next_partial_bytes(end)
        } else {
            0
        };
        let selection = self.selection.as_ref().map_or(0, |s| {
            s.scratch_growth_bytes(end) + s.summary_growth(slot, end) * size_of::<u32>()
        });
        let fetch_len = self.fetch_growth(end)?;
        let bytes =
            table_len * size_of::<u64>() + partial + selection + fetch_len * size_of::<u32>();
        if count == 0 && bytes == 0 {
            return Ok(true);
        }
        let free = loop {
            let free = device
                .pager_headroom(
                    overhead + self.allocation(),
                    self.headroom_reserve(),
                )?
                .available();
            if free >= bytes {
                break free;
            }
            if !spill {
                return Ok(false);
            }
            if let Some(owner) = self.evict(device, overhead)? {
                owner.retire()?;
            } else {
                // Estimates guide placement; mandated metadata still gets an actual attempt.
                break free;
            }
        };
        if fetch_len != 0 {
            device.check_required_kv(overhead + self.allocation(), fetch_len * size_of::<u32>())?;
            self.fetch = Some(device.stream.alloc_zeros(fetch_len)?);
        }
        if partial != 0 {
            self.reserve_decode_partial(device, overhead, end)?;
        }
        let occupied = overhead + self.allocation();
        if let Some(s) = &mut self.selection {
            s.grow(device, occupied, slot, previous, end)?;
        }
        if table_len != 0 {
            device.check_required_kv(overhead + self.allocation(), table_len * size_of::<u64>())?;
            let mut next = device.stream.alloc_zeros(table_len)?;
            let visit = &mut self.visits[slot];
            if let Some(previous) = &visit.table {
                device
                    .stream
                    .memcpy_dtod(previous, &mut next.slice_mut(..previous.len()))?;
            }
            visit.table = Some(next);
        }
        let mut new_pages = self.payload_room(free.saturating_sub(bytes));
        let page_words = self.mode.page_bytes() / size_of::<u16>();
        for _ in 0..count {
            let mut page = None;
            let attempted = new_pages != 0;
            if attempted {
                new_pages -= 1;
                page = DevicePage::allocate_words(
                    &device.stream,
                    page_words,
                                    )?;
            }
            let page = match page {
                Some(page) => page,
                None if !spill => return Ok(false),
                None => {
                    // Commit the old packed bytes before moving the live range.
                    // The same-stream append can then reassign that exact allocation.
                    new_pages = 0;
                    match self.evict(device, overhead)? {
                        Some(owner) => owner,
                        None if !attempted && self.payload_room(usize::MAX) > 0 => {
                            device.check_required_kv(
                                overhead + self.allocation(),
                                self.mode.page_bytes() + self.cold.staging_pending_bytes(),
                            )?;
                            DevicePage::allocate_words(
                                &device.stream,
                                page_words,
                                                            )?
                            .ok_or(crate::CacheError::AllocationFailed {
                                buffer: "required recent WHT page",
                            })?
                        }
                        None => {
                            return Err(crate::CacheError::WhtDeviceFull.into());
                        }
                    }
                }
            };
            let visit = &mut self.visits[slot];
            let index = visit.pages.len();
            visit.pages.push(Page::Device(page));
            self.pages += 1;
            let Page::Device(page) = &visit.pages[index] else {
                unreachable!()
            };
            device.publish_page_encoding(
                page.buffer(),
                visit.table.as_mut().unwrap(),
                index,
                false,
            )?;
        }
        Ok(true)
    }
}

pub(crate) struct VisitSnapshot {
    pub(crate) slot: usize,
    pub(crate) rows: usize,
    pub(crate) pages: Vec<Vec<u16>>,
    pub(crate) summaries: Option<Vec<u32>>,
}

pub(crate) struct WhtSnapshot {
    pub(crate) mode: Mode,
    pub(crate) has_recent: bool,
    pub(crate) has_selection: bool,
    pub(crate) top: usize,
    pub(crate) visits: Vec<VisitSnapshot>,
}

impl WhtSnapshot {
    pub(crate) fn bytes(&self) -> usize {
        self.visits
            .iter()
            .map(|v| {
                v.pages.iter().map(|p| p.len() * size_of::<u16>()).sum::<usize>()
                    + v.summaries.as_ref().map_or(0, |s| s.len() * size_of::<u32>())
            })
            .sum()
    }
}

impl Pool {
    fn live_page_count(&self, visit: &Visit) -> usize {
        let want = if self.recent.is_some() {
            visit.rows / PAGE_ROWS
        } else {
            visit.rows.div_ceil(PAGE_ROWS)
        };
        want.min(visit.pages.len())
    }

    pub(crate) fn snapshot_bytes(&self) -> usize {
        let page_bytes = self.mode.page_bytes();
        self.visits
            .iter()
            .enumerate()
            .map(|(slot, v)| {
                let pages = self.live_page_count(v) * page_bytes;
                let summaries = if self.selection.as_ref().is_some_and(|s| s.summaries[slot].is_some()) {
                    summary_prefix(v.rows).len() * size_of::<u32>()
                } else {
                    0
                };
                pages + summaries
            })
            .sum()
    }

    pub(crate) fn capture_snapshot(&self, device: &Device) -> Result<WhtSnapshot> {
        let mut visits = Vec::new();
        for (slot, visit) in self.visits.iter().enumerate() {
            if visit.rows == 0 && visit.pages.is_empty() {
                continue;
            }
            let live_pages = self.live_page_count(visit);
            let mut pages = Vec::with_capacity(live_pages);
            for page in &visit.pages[..live_pages] {
                let words = match page {
                    Page::Device(owner) => device.stream.clone_dtoh(owner.buffer())?,
                    Page::Backed(loc) => self.cold.read_page(*loc)?,
                };
                pages.push(words);
            }
            let summaries = if let Some(sel) = &self.selection {
                if let Some(buf) = &sel.summaries[slot] {
                    let prefix = summary_prefix(visit.rows);
                    if prefix.is_empty() {
                        Some(Vec::new())
                    } else {
                        Some(device.stream.clone_dtoh(&buf.buffer().slice(prefix))?)
                    }
                } else {
                    None
                }
            } else {
                None
            };
            visits.push(VisitSnapshot {
                slot,
                rows: visit.rows,
                pages,
                summaries,
            });
        }
        device.stream.synchronize()?;
        let (has_selection, top) = self
            .selection
            .as_ref()
            .map_or((false, 0), |s| (true, s.top));
        Ok(WhtSnapshot {
            mode: self.mode,
            has_recent: self.recent.is_some(),
            has_selection,
            top,
            visits,
        })
    }

    pub(crate) fn restore_snapshot(
        &mut self,
        device: &Device,
        overhead: usize,
        snap: &WhtSnapshot,
    ) -> Result<()> {
        assert_eq!(self.mode, snap.mode);
        let page_words = self.mode.page_bytes() / size_of::<u16>();
        for vs in &snap.visits {
            if vs.rows == 0 && vs.pages.is_empty() {
                continue;
            }
            let slot = vs.slot;
            let count = vs.pages.len();
            let occupied = overhead + self.allocation();
            if let Some(sel) = &mut self.selection {
                sel.grow(device, occupied, slot, 0, vs.rows)?;
                if let (Some(words), Some(buf)) = (&vs.summaries, &mut sel.summaries[slot]) {
                    if !words.is_empty() {
                        device
                            .stream
                            .memcpy_htod(words, &mut buf.buffer_mut().slice_mut(..words.len()))?;
                    }
                }
            }
            let fetch_len = self.fetch_growth(vs.rows)?;
            if fetch_len != 0 {
                device.check_required_kv(
                    overhead + self.allocation(),
                    fetch_len * size_of::<u32>(),
                )?;
                self.fetch = Some(device.stream.alloc_zeros(fetch_len)?);
            }
            self.reserve_decode_partial(device, overhead, vs.rows)?;
            let table_len = if count != 0 { table_capacity(count)? } else { 0 };
            if table_len != 0 {
                device.check_required_kv(
                    overhead + self.allocation(),
                    table_len * size_of::<u64>(),
                )?;
                self.visits[slot].table = Some(device.stream.alloc_zeros(table_len)?);
            }
            // Keep sealed pages resident on device if VRAM permits; otherwise spill
            // oldest prefix pages to cold backing while keeping any live recent suffix resident.
            let max_spill = if self.recent.is_some() {
                (vs.rows / PAGE_ROWS).min(count)
            } else {
                far_pages(vs.rows).min(count)
            };
            let free = device
                .pager_headroom(
                    overhead + self.allocation(),
                    self.headroom_reserve(),
                )?
                .available();
            let can_fit = self.payload_room(free);
            let spill_count = count
                .saturating_sub(can_fit)
                .min(max_spill);
            for (index, words) in vs.pages.iter().enumerate() {
                assert_eq!(words.len(), page_words);
                let charge = overhead + self.allocation();
                let page = if index < spill_count {
                    let loc = self.cold.spill_host(&device.stream, words, |bytes| {
                        device.check_required_kv(charge, bytes)
                    })?;
                    self.visits[slot].first_device = index + 1;
                    Page::Backed(loc)
                } else {
                    let mut owner = DevicePage::allocate_words(&device.stream, page_words)?
                        .ok_or(crate::CacheError::AllocationFailed {
                            buffer: "WHT page while restoring snapshot",
                        })?;
                    device.stream.memcpy_htod(words, owner.buffer_mut())?;
                    device.publish_page_encoding(
                        owner.buffer(),
                        self.visits[slot].table.as_mut().unwrap(),
                        index,
                        false,
                    )?;
                    self.pages += 1;
                    Page::Device(owner)
                };
                self.visits[slot].pages.push(page);
            }
            self.visits[slot].rows = vs.rows;
        }
        device.stream.synchronize()?;
        Ok(())
    }
}

#[cfg(all(test, all(feature = "rocm", feature = "iq3")))]
#[test]
fn trial_never_turns_rejected_suffix_into_an_eviction_source() {
    let pos = EXT + 3 * PAGE_ROWS - 2;
    let mut pool = Pool::new(Mode::Kv4, 32 * PAGE_ROWS, 2, None, &inkspren_core::runtime::SparseOptions::default()).unwrap();
    let slot = 0;
    let visit = &mut pool.visits[slot];
    visit.rows = pos + 4;
    visit.first_device = far_pages(pos);
    let mut slots = [false; N_SLOT];
    slots[slot] = true;
    pool.trial = Some(Trial { pos, end: pos + 4, slots });
    assert_eq!(pool.eviction_slot(), None);
    pool.finish_trial(0);
    assert_eq!(pool.visits[slot].rows, pos);
    assert_eq!(pool.eviction_slot(), None);
}

#[test]
fn payload_matches_pinned_pool_without_shared_slab_padding() {
    assert_eq!(Mode::K3V2.page_bytes(), 86_016);
    assert_eq!(Mode::Kv4.page_bytes(), 135_168);
    assert_eq!(Mode::K3V2.page_bytes() * 16, 1_376_256);
}

#[test]
fn selector_workspace_tracks_reserved_pages_across_old_cap() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    let anchors = [0, 31, 2047, 2048, 8593, 16384];
    let mut previous = Vec::new();
    for (rows, logical, pages, work, pins) in [
        (262_144usize, 2048, 2048, NKV * SELECT_GROUPS * (2048 + 64), 64),
        (262_145, 2049, 4096, NKV * SELECT_GROUPS * (4096 + 128), 128),
        (1_099_999, 8594, 16384, NKV * SELECT_GROUPS * (16384 + 512), 512),
    ] {
        assert_eq!(rows.div_ceil(PAGE_ROWS), logical);
        assert_eq!(allocation_pages(logical, limit), pages);
        let layout = ScratchLayout::new(pages, true);
        assert_eq!((layout.work, layout.pins), (work, pins));
        assert_eq!(ScratchLayout::new(pages, false).words(), work);
        let mask = layout.pin_words(pages, &anchors);
        assert_eq!(&mask[..previous.len()], &previous);
        for p in 0..pages {
            assert_eq!(mask[p / 32] & (1 << (p % 32)) != 0, anchors.contains(&p));
        }
        previous = mask;
    }
    assert_eq!(allocation_pages(2049, 2049), 2049);
}

#[test]
fn summary_growth_copies_only_initialized_complete_pages() {
    let limit = super::super::super::MAX_POSITION_ROWS.div_ceil(PAGE_ROWS);
    for (old_rows, new_rows, sealed, allocated) in [
        (262_143, 262_144, 2047, 2048),
        (262_144, 262_145, 2048, 2048),
        (524_289, 1_099_999, 4096, 16384),
    ] {
        let prefix = summary_prefix(old_rows);
        assert_eq!(prefix, 0..sealed * SUMMARY_WORDS);
        assert_eq!(allocation_pages(new_rows / PAGE_ROWS, limit), allocated);
        let previous: Vec<_> = (0..prefix.end).map(|i| i as u32).collect();
        let mut next = vec![u32::MAX; allocated * SUMMARY_WORDS];
        next[prefix.clone()].copy_from_slice(&previous[prefix.clone()]);
        assert_eq!(&next[..prefix.end], &previous);
        assert!(next[prefix.end..].iter().all(|&v| v == u32::MAX));
    }
}

#[test]
fn cold_recycling_protects_the_first_query_window_and_uncommitted_rows() -> Result<()> {
    let mut pool = Pool::new(Mode::Kv4, 16_384, 2, None, &inkspren_core::runtime::SparseOptions::default())?;
    pool.visits[0].rows = EXT + PAGE_ROWS - 2;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[0].rows += 1;
    assert_eq!(pool.eviction_slot(), Some(0));
    pool.visits[0].first_device = 1;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[1].rows = EXT + PAGE_ROWS - 1;
    assert_eq!(pool.eviction_slot(), Some(1));
    pool.visits[1].first_device = 1;
    assert_eq!(pool.eviction_slot(), None);
    pool.visits[0].rows += PAGE_ROWS;
    assert_eq!(pool.eviction_slot(), Some(0));
    Ok(())
}

#[test]
fn snapshot_excludes_preallocated_unsealed_pages() -> Result<()> {
    let mut pool = Pool::new(Mode::Kv4, 262_144, 2, None, &inkspren_core::runtime::SparseOptions::default())?;
    // Reproduces the exact NodeBB turn-163 state: 1,428 sealed pages (182,784 rows)
    // with 55 extra preallocated unsealed pages in `visit.pages`.
    pool.visits[0].rows = 1_428 * PAGE_ROWS;
    for i in 0..1_483 {
        pool.visits[0]
            .pages
            .push(Page::Backed(cold::Location::Ram(i as u64)));
    }
    assert_eq!(pool.live_page_count(&pool.visits[0]), 1_428);
    assert_eq!(pool.snapshot_bytes(), 1_428 * Mode::Kv4.page_bytes());
    // Non-hybrid partial tail row keeps the active tail page but still drops unsealed pages beyond it.
    pool.visits[0].rows = 1_428 * PAGE_ROWS + 17;
    assert_eq!(pool.live_page_count(&pool.visits[0]), 1_429);
    assert_eq!(pool.snapshot_bytes(), 1_429 * Mode::Kv4.page_bytes());
    Ok(())
}
