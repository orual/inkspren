use super::super::{PageBacking, host_fits_page, open_disk};
use super::Result;
use crate::driver::{
    Buffer, DevicePtr, DeviceRepr, Event, HostBuffer, HostPrefix, HostRange, Stream,
    ValidAsZeroBits, alloc_pinned,
};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Location {
    Ram(u64),
    File(u64),
}

#[derive(Default)]
pub struct Traffic {
    pub d2h: u64,
    pub h2d_calls: u64,
    pub table_h2d: u64,
    pub table_uploads: u64,
    pub pinned_reuse_wait: Duration,
    pub spill_copy_wait: Duration,
    pub h2d: u64,
    pub ram_read: u64,
    pub disk_read: u64,
    pub disk_written: u64,
    pub skipped_cold: u64,
    pub selector_readback: u64,
    pub selector_wait: Duration,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

pub(super) struct Backing {
    page_bytes: usize,
    ram_limit: u64,
    file_limit: u64,
    directory: Option<PathBuf>,
    ram: PageBacking,
    file: Option<PageBacking>,
}

const KV4_FULL_PAGE_BYTES: usize = 135_168;
const KV4_V_ONLY_PAGE_BYTES: usize = 67_584;
const KV4_V_CODES_BYTE_OFF: u64 = 65_536;
const KV4_V_CODES_WORDS: usize = 32_768;
const KV4_V_SCALES_BYTE_OFF: u64 = 133_120;
const KV4_V_SCALES_WORDS: usize = 1_024;
const KV4_V_ONLY_WORDS: usize = KV4_V_CODES_WORDS + KV4_V_SCALES_WORDS;
const V_ONLY_PTR_TAG: u64 = 1;

impl Backing {
    pub(super) fn new(
        page_bytes: usize,
        ram_limit: u64,
        file_limit: u64,
        directory: Option<PathBuf>,
    ) -> Self {
        Self {
            page_bytes,
            ram_limit,
            file_limit,
            directory,
            ram: PageBacking::ram(ram_limit),
            file: None,
        }
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        [
            self.ram.len_bytes(),
            self.file.as_ref().map_or(0, PageBacking::len_bytes),
        ]
    }

    fn reserve(&mut self) -> Result<()> {
        let size = self.page_bytes as u64;
        if self.file.is_none()
            && self.ram.len_bytes() + size <= self.ram_limit
            && host_fits_page(self.page_bytes).unwrap_or(false)
        {
            return Ok(());
        }
        self.reserve_file()
    }

    fn reserve_file(&mut self) -> Result<()> {
        if self.file.as_ref().map_or(0, PageBacking::len_bytes) + self.page_bytes as u64
            > self.file_limit
        {
            return Err(crate::CacheError::WhtBackingLimitReached.into());
        }
        if self.file.is_none() {
            self.file = Some(open_disk(&mut self.directory, self.file_limit)?);
        }
        Ok(())
    }

    fn append(&mut self, words: &[u16]) -> Result<Location> {
        assert_eq!(size_of_val(words), self.page_bytes);
        if self.file.is_none() {
            match self.ram.append(words) {
                Ok(offset) => return Ok(Location::Ram(offset)),
                Err(err) if err.kind() == std::io::ErrorKind::OutOfMemory => self.reserve_file()?,
                Err(err) => return Err(err.into()),
            }
        }
        Ok(Location::File(self.file.as_mut().unwrap().append(words)?))
    }

    fn read(&self, place: Location, dest: &mut [u16]) -> Result<()> {
        assert_eq!(size_of_val(dest), self.page_bytes);
        match place {
            Location::Ram(offset) => self.ram.read(offset, dest)?,
            Location::File(offset) => self
                .file
                .as_ref()
                .expect("committed private file")
                .read(offset, dest)?,
        }
        Ok(())
    }

    /// Read only the V-plane (codes + scales) of a full KV4 page into a 67,584-byte
    /// V-only buffer (`[V_codes (32768 u16), V_scales (1024 u16)]`).
    fn read_v_only_kv4(&self, place: Location, dest: &mut [u16]) -> Result<()> {
        debug_assert_eq!(self.page_bytes, KV4_FULL_PAGE_BYTES);
        assert_eq!(dest.len(), KV4_V_ONLY_WORDS);
        let (v_codes, v_scales) = dest.split_at_mut(KV4_V_CODES_WORDS);
        match place {
            Location::Ram(offset) => {
                self.ram.read(offset + KV4_V_CODES_BYTE_OFF, v_codes)?;
                self.ram.read(offset + KV4_V_SCALES_BYTE_OFF, v_scales)?;
            }
            Location::File(offset) => {
                let file = self.file.as_ref().expect("committed private file");
                file.read(offset + KV4_V_CODES_BYTE_OFF, v_codes)?;
                file.read(offset + KV4_V_SCALES_BYTE_OFF, v_scales)?;
            }
        }
        Ok(())
    }
}

pub(crate) const FETCH_PAGES: usize = 32;
pub(crate) const ASYNC_FETCH_PAGES: usize = 128;

struct Stage {
    host: HostBuffer<u16>,
    payload: Buffer<u16>,
    host_table: HostBuffer<u64>,
    table: Buffer<u64>,
}

fn pinned<T: ValidAsZeroBits + DeviceRepr>(
    stream: &Arc<Stream>,
    words: usize,
) -> Result<HostBuffer<T>> {
    // SAFETY: the fresh allocation is initialized before exposing a safe slice.
    let mut buffer = unsafe { alloc_pinned::<T>(stream.context(), words)? };
    unsafe { buffer.as_mut_ptr()?.write_bytes(0, words) };
    Ok(buffer)
}

impl Stage {
    fn new(stream: &Arc<Stream>, page_words: usize) -> Result<Self> {
        Self::new_with_pages(stream, page_words, FETCH_PAGES)
    }

    fn new_with_pages(stream: &Arc<Stream>, page_words: usize, batch_pages: usize) -> Result<Self> {
        let words = batch_pages * page_words;
        Ok(Self {
            host: pinned(stream, words)?,
            payload: stream.alloc_zeros(words)?,
            host_table: pinned(stream, batch_pages)?,
            table: stream.alloc_zeros(batch_pages)?,
        })
    }
}

const COLD_CACHE_TIERS: &[usize] = &[
    32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1536, 1024, 768, 512, 256, 128, 64,
];

struct ColdCache {
    pool: Buffer<u16>,
    pool_base: u64,
    cap: usize,
    slots: Vec<Option<Location>>,
    used_at: Vec<u64>,
    hits: Vec<u8>,
    index: HashMap<Location, usize>,
    next_free: usize,
    clock_hand: usize,
    tick: u64,
    table_host: [HostBuffer<u64>; 2],
    table_dev: [Buffer<u64>; 2],
    table_cap: usize,
    table_stage: usize,
    dma_stage: usize,
}

impl ColdCache {
    fn new(stream: &Arc<Stream>, cap: usize, page_words: usize) -> Result<Self> {
        let pool = stream.alloc_zeros(cap * page_words)?;
        let (base, access) = pool.device_ptr(stream);
        let pool_base = base as u64;
        drop(access);
        let init_table = 256;
        Ok(Self {
            pool,
            pool_base,
            cap,
            slots: vec![None; cap],
            used_at: vec![0; cap],
            hits: vec![0; cap],
            index: HashMap::with_capacity(cap),
            next_free: 0,
            clock_hand: 0,
            tick: 0,
            table_host: [pinned(stream, init_table)?, pinned(stream, init_table)?],
            table_dev: [
                stream.alloc_zeros(init_table)?,
                stream.alloc_zeros(init_table)?,
            ],
            table_cap: init_table,
            table_stage: 0,
            dma_stage: 0,
        })
    }

    fn bytes(&self, page_bytes: usize) -> [usize; 2] {
        let table = 2 * self.table_cap * size_of::<u64>();
        [self.cap * page_bytes + table, table]
    }

    fn ensure_table(&mut self, stream: &Arc<Stream>, needed: usize) -> Result<()> {
        if needed <= self.table_cap {
            return Ok(());
        }
        let next = needed.next_power_of_two().max(256);
        stream.synchronize()?;
        self.table_host = [pinned(stream, next)?, pinned(stream, next)?];
        self.table_dev = [stream.alloc_zeros(next)?, stream.alloc_zeros(next)?];
        self.table_cap = next;
        Ok(())
    }
}

pub(crate) struct Cold {
    stages: Option<[Stage; 2]>,
    async_stages: Option<[Stage; 2]>,
    dma_stream: Option<Arc<Stream>>,
    fold_done: [Option<Event>; 2],
    async_dma: bool,
    v_only: bool,
    cache: Option<ColdCache>,
    cache_reserve_pages: usize,
    backing: Backing,
    pub(crate) traffic: Traffic,
}

impl Cold {
    pub(super) fn new(backing: Backing, async_dma: bool) -> Self {
        if async_dma {
            eprintln!(
                "[wht] async dual-stream DMA enabled (batch={} pages, bypasses ColdCache on dense full-kv4)",
                ASYNC_FETCH_PAGES
            );
        }
        Self {
            stages: None,
            async_stages: None,
            dma_stream: None,
            fold_done: [None, None],
            async_dma,
            v_only: false,
            cache: None,
            cache_reserve_pages: 0,
            backing,
            traffic: Traffic::default(),
        }
    }

    pub(super) fn enable_v_only(&mut self, double_default_reserve: bool) {
        if self.stages.is_some() || self.backing.page_bytes != KV4_FULL_PAGE_BYTES {
            return;
        }
        if !self.v_only {
            self.v_only = true;
            if double_default_reserve {
                self.cache_reserve_pages = (self.cache_reserve_pages * 2).min(32768);
            }
        }
    }

    fn cache_page_bytes(&self) -> usize {
        if self.v_only {
            KV4_V_ONLY_PAGE_BYTES
        } else {
            self.backing.page_bytes
        }
    }

    pub(crate) fn async_dma_enabled(&self) -> bool {
        self.async_dma
    }

    pub(super) fn with_cache_reserve(mut self, pages: usize) -> Self {
        self.cache_reserve_pages = pages;
        self
    }

    pub(super) fn bytes(&self) -> [u64; 2] {
        self.backing.bytes()
    }

    #[cfg(all(test, feature = "rocm"))]
    pub(super) fn restrict_backing(&mut self, ram: Option<u64>, file: Option<u64>) {
        assert_eq!(self.bytes(), [0, 0]);
        if let Some(bytes) = ram {
            self.backing.ram_limit = bytes;
            self.backing.ram = PageBacking::ram(bytes);
        }
        if let Some(bytes) = file {
            self.backing.file_limit = bytes;
        }
    }

    pub(crate) fn staging_pending_bytes(&self) -> usize {
        if self.stages.is_none() {
            self.stage_bytes()
        } else {
            0
        }
    }

    pub(crate) fn cache_reserve_bytes(&self) -> usize {
        if self.stages.is_none() {
            self.cache_reserve_pages * self.cache_page_bytes()
        } else {
            0
        }
    }

    /// Largest cold-cache tier that stays proportional to the current resident page count.
    pub(crate) fn proportional_cache_reserve_bytes(
        &self,
        resident_pages: usize,
        payload_cap: Option<usize>,
    ) -> usize {
        if self.stages.is_some() || self.cache_reserve_pages == 0 {
            return 0;
        }
        let max_pages = (resident_pages * 3 / 2).min(self.cache_reserve_pages);
        let page_bytes = self.cache_page_bytes();
        COLD_CACHE_TIERS
            .iter()
            .copied()
            .find(|&tier| {
                tier <= max_pages
                    && payload_cap.is_none_or(|cap| cap >= 2 * tier * page_bytes)
            })
            .map_or(0, |tier| tier * page_bytes)
    }

    pub(super) fn workspace(&self) -> [usize; 2] {
        let staged = self.stages.as_ref().map_or(0, |_| self.stage_bytes());
        let [cdev, chost] = self
            .cache
            .as_ref()
            .map_or([0, 0], |c| c.bytes(self.cache_page_bytes()));
        [staged + cdev, staged + chost]
    }

    fn stage_bytes(&self) -> usize {
        2 * FETCH_PAGES * (self.backing.page_bytes + size_of::<u64>())
    }

    fn ensure_stages(
        &mut self,
        stream: &Arc<Stream>,
        mut admit_stages: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if self.stages.is_some() {
            return Ok(());
        }
        let stage_bytes = self.stage_bytes();
        admit_stages(stage_bytes)?;
        let page_words = self.backing.page_bytes / size_of::<u16>();
        self.stages = Some([
            Stage::new(stream, page_words)?,
            Stage::new(stream, page_words)?,
        ]);
        if self.cache_reserve_pages > 0 {
            let cache_page_bytes = self.cache_page_bytes();
            let cache_page_words = cache_page_bytes / size_of::<u16>();
            for &cap in COLD_CACHE_TIERS {
                if cap > self.cache_reserve_pages {
                    continue;
                }
                let cache_bytes = cap * cache_page_bytes + 2 * 256 * size_of::<u64>();
                if admit_stages(stage_bytes + cache_bytes).is_ok() {
                    if let Ok(cache) = ColdCache::new(stream, cap, cache_page_words) {
                        eprintln!(
                            "[wht] cold cache allocated: {} pages{} ({:.1} MiB)",
                            cap,
                            if self.v_only { " (V-only)" } else { "" },
                            cache_bytes as f64 / (1024.0 * 1024.0)
                        );
                        self.cache = Some(cache);
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn read_page(&self, place: Location) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.backing.page_bytes / size_of::<u16>()];
        self.backing.read(place, &mut out)?;
        Ok(out)
    }

    pub(super) fn spill_host(
        &mut self,
        stream: &Arc<Stream>,
        words: &[u16],
        admit_stages: impl FnMut(usize) -> Result<()>,
    ) -> Result<Location> {
        self.backing.reserve()?;
        self.ensure_stages(stream, admit_stages)?;
        let place = self.backing.append(words)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += self.backing.page_bytes as u64;
        }
        Ok(place)
    }

    pub(super) fn spill(
        &mut self,
        stream: &Arc<Stream>,
        page: &Buffer<u16>,
        admit_stages: impl FnMut(usize) -> Result<()>,
        mut on_payload: impl FnMut(&[u16]),
    ) -> Result<Location> {
        self.backing.reserve()?;
        self.ensure_stages(stream, admit_stages)?;
        let n = self.backing.page_bytes;
        let host = &mut self.stages.as_mut().unwrap()[0].host;
        let words = n / size_of::<u16>();
        let started = Instant::now();
        stream.memcpy_dtoh(page, &mut HostPrefix(host, words))?;
        // Borrowing the pinned buffer waits on its DMA event on either backend.
        let payload = &host.as_slice()?[..words];
        self.traffic.spill_copy_wait += started.elapsed();
        self.traffic.d2h += n as u64;
        on_payload(payload);
        let place = self.backing.append(payload)?;
        if matches!(place, Location::File(_)) {
            self.traffic.disk_written += n as u64;
        }
        Ok(place)
    }

    /// Resolve all selected cold pages in `0..range_len` via the GPU-resident LRU cache,
    /// DMA'ing only missed pages from RAM/disk and returning a single device pointer table
    /// covering `0..range_len`. Returns `Ok(None)` if the cache is absent or too small
    /// for `selected.len()` (caller falls back to chunked `fetch_batch` streaming).
    pub(crate) fn fetch_cached_range(
        &mut self,
        stream: &Arc<Stream>,
        range_len: usize,
        selected: &[(usize, Location)],
    ) -> Result<Option<&Buffer<u64>>> {
        let Some(cache) = self.cache.as_mut() else {
            return Ok(None);
        };
        if selected.len() > cache.cap {
            return Ok(None);
        }
        cache.ensure_table(stream, range_len)?;
        cache.tick = cache.tick.wrapping_add(1);
        let now = cache.tick;

        // Pass 1: pin all currently cached entries used by this call so misses cannot evict them.
        for &(_, loc) in selected {
            if let Some(&slot) = cache.index.get(&loc) {
                cache.used_at[slot] = now;
                cache.hits[slot] = cache.hits[slot].saturating_add(1).min(3);
            }
        }

        // Pass 2: assign victim slots in O(1) amortized via second-chance CLOCK.
        // Newly inserted pages start with hits=1 (surviving one sweep so the next decode step
        // can hit them instead of thrashing across layers), while recurrent pages climb to 3.
        let mut misses: Vec<(Location, usize)> = Vec::new();
        for &(_, loc) in selected {
            if cache.index.contains_key(&loc) {
                self.traffic.cache_hits += 1;
            } else {
                let victim = if cache.next_free < cache.cap {
                    let s = cache.next_free;
                    cache.next_free += 1;
                    s
                } else {
                    let cap = cache.cap;
                    let mut hand = cache.clock_hand;
                    let found = loop {
                        if cache.used_at[hand] != now {
                            if cache.hits[hand] == 0 {
                                break hand;
                            }
                            cache.hits[hand] -= 1;
                        }
                        hand += 1;
                        if hand == cap {
                            hand = 0;
                        }
                    };
                    cache.clock_hand = if found + 1 == cap { 0 } else { found + 1 };
                    found
                };
                debug_assert!(cache.used_at[victim] != now);
                if let Some(old) = cache.slots[victim] {
                    cache.index.remove(&old);
                }
                cache.slots[victim] = Some(loc);
                cache.used_at[victim] = now;
                cache.hits[victim] = 1;
                cache.index.insert(loc, victim);
                misses.push((loc, victim));
                self.traffic.cache_misses += 1;
            }
        }

        let v_only = self.v_only;
        let n = if v_only { KV4_V_ONLY_PAGE_BYTES } else { self.backing.page_bytes };
        let page_words = n / size_of::<u16>();

        // Pass 3: stage and DMA ONLY missed pages into their assigned GPU cache slots.
        if !misses.is_empty() {
            let stages = self.stages.as_mut().expect("cold pages have staging");
            for chunk in misses.chunks(FETCH_PAGES) {
                let st = cache.dma_stage % 2;
                cache.dma_stage += 1;
                let io = &mut stages[st];
                let started = Instant::now();
                let words = io.host.as_mut_slice()?;
                self.traffic.pinned_reuse_wait += started.elapsed();
                for (i, &(loc, _)) in chunk.iter().enumerate() {
                    let dst = &mut words[i * page_words..(i + 1) * page_words];
                    if v_only {
                        self.backing.read_v_only_kv4(loc, dst)?;
                    } else {
                        self.backing.read(loc, dst)?;
                    }
                    match loc {
                        Location::Ram(_) => self.traffic.ram_read += n as u64,
                        Location::File(_) => self.traffic.disk_read += n as u64,
                    }
                }
                let mut idx = 0;
                while idx < chunk.len() {
                    let start_slot = chunk[idx].1;
                    let mut len = 1;
                    while idx + len < chunk.len() && chunk[idx + len].1 == start_slot + len {
                        len += 1;
                    }
                    let src_range = idx * page_words..(idx + len) * page_words;
                    let dst_range = start_slot * page_words..(start_slot + len) * page_words;
                    stream.memcpy_htod(
                        &HostRange(&mut io.host, src_range),
                        &mut cache.pool.slice_mut(dst_range),
                    )?;
                    self.traffic.h2d += (len * n) as u64;
                    self.traffic.h2d_calls += 1;
                    idx += len;
                }
            }
        }

        // Pass 4: populate device pointer table for selected entries and upload in one DMA.
        let tslot = cache.table_stage % 2;
        cache.table_stage += 1;
        let pool_base = cache.pool_base;
        let ptr_tag = if v_only { V_ONLY_PTR_TAG } else { 0 };
        let started = Instant::now();
        let pointers = cache.table_host[tslot].as_mut_slice()?;
        self.traffic.pinned_reuse_wait += started.elapsed();
        pointers[..range_len].fill(0);
        for &(logical, loc) in selected {
            let slot = cache.index[&loc];
            pointers[logical] = (pool_base + (slot * n) as u64) | ptr_tag;
        }
        stream.memcpy_htod(
            &HostPrefix(&mut cache.table_host[tslot], range_len),
            &mut cache.table_dev[tslot],
        )?;
        self.traffic.table_h2d += (range_len * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        self.traffic.skipped_cold += range_len.saturating_sub(selected.len()) as u64;
        Ok(Some(&cache.table_dev[tslot]))
    }

    /// Logical entries correspond to the caller's contiguous window; holes remain zero.
    /// All readers must run on `stream` before reusing the same stage.
    pub(crate) fn fetch_batch(
        &mut self,
        stream: &Arc<Stream>,
        places: &[Option<Location>],
        stage: usize,
    ) -> Result<&Buffer<u64>> {
        assert!(!places.is_empty() && places.len() <= FETCH_PAGES);
        let io = &mut self.stages.as_mut().expect("cold pages have staging")[stage];
        let n = self.backing.page_bytes;
        let (base, access) = io.payload.device_ptr(stream);
        drop(access);
        let started = Instant::now();
        let pointers = io.host_table.as_mut_slice()?;
        let words = io.host.as_mut_slice()?;
        self.traffic.pinned_reuse_wait += started.elapsed();
        let count = fill_batch(places, pointers, words, base as u64, n, |place, dest| {
            self.backing.read(place, dest)?;
            match place {
                Location::Ram(_) => self.traffic.ram_read += n as u64,
                Location::File(_) => self.traffic.disk_read += n as u64,
            }
            Ok(())
        })?;
        self.traffic.skipped_cold += (places.len() - count) as u64;
        if count != 0 {
            let words = count * (n / size_of::<u16>());
            stream.memcpy_htod(&HostPrefix(&mut io.host, words), &mut io.payload)?;
            self.traffic.h2d += (count * n) as u64;
            self.traffic.h2d_calls += 1;
        }
        stream.memcpy_htod(&HostPrefix(&mut io.host_table, places.len()), &mut io.table)?;
        self.traffic.table_h2d += (places.len() * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        Ok(&io.table)
    }

    /// Double-buffered dual-stream async DMA fetch (`INK_COLD_ASYNC_DMA=1`).
    /// Overlaps CPU staging + PCIe H2D copy on a dedicated `dma_stream` with GPU
    /// `WhtFoldPagesKv4` executing on `compute_stream` for the opposite stage.
    pub(crate) fn fetch_batch_async(
        &mut self,
        compute_stream: &Arc<Stream>,
        places: &[Option<Location>],
        stage: usize,
    ) -> Result<&Buffer<u64>> {
        assert!(!places.is_empty() && places.len() <= ASYNC_FETCH_PAGES);
        let n = self.backing.page_bytes;
        let page_words = n / size_of::<u16>();
        if self.dma_stream.is_none() {
            self.dma_stream = Some(compute_stream.context().new_stream()?);
        }
        if self.async_stages.is_none() {
            let dma = self.dma_stream.as_ref().unwrap();
            self.async_stages = Some([
                Stage::new_with_pages(dma, page_words, ASYNC_FETCH_PAGES)?,
                Stage::new_with_pages(dma, page_words, ASYNC_FETCH_PAGES)?,
            ]);
        }
        if let Some(ev) = self.fold_done[stage].take() {
            let started = Instant::now();
            ev.synchronize()?;
            self.traffic.pinned_reuse_wait += started.elapsed();
        }
        let dma = self.dma_stream.as_ref().unwrap();
        let io = &mut self.async_stages.as_mut().unwrap()[stage];
        let (base, access) = io.payload.device_ptr(dma);
        drop(access);
        let pointers = io.host_table.as_mut_slice()?;
        let words = io.host.as_mut_slice()?;
        let count = fill_batch(places, pointers, words, base as u64, n, |place, dest| {
            self.backing.read(place, dest)?;
            match place {
                Location::Ram(_) => self.traffic.ram_read += n as u64,
                Location::File(_) => self.traffic.disk_read += n as u64,
            }
            Ok(())
        })?;
        self.traffic.skipped_cold += (places.len() - count) as u64;
        if count != 0 {
            let total_words = count * page_words;
            dma.memcpy_htod(&HostPrefix(&mut io.host, total_words), &mut io.payload)?;
            self.traffic.h2d += (count * n) as u64;
            self.traffic.h2d_calls += 1;
        }
        dma.memcpy_htod(&HostPrefix(&mut io.host_table, places.len()), &mut io.table)?;
        self.traffic.table_h2d += (places.len() * size_of::<u64>()) as u64;
        self.traffic.table_uploads += 1;
        let dma_done = dma.record_event(None)?;
        compute_stream.wait(&dma_done)?;
        Ok(&io.table)
    }

    pub(crate) fn mark_stage_folded(
        &mut self,
        compute_stream: &Arc<Stream>,
        stage: usize,
    ) -> Result<()> {
        self.fold_done[stage] = Some(compute_stream.record_event(None)?);
        Ok(())
    }
}

fn fill_batch(
    places: &[Option<Location>],
    pointers: &mut [u64],
    out: &mut [u16],
    base: u64,
    page_bytes: usize,
    mut read: impl FnMut(Location, &mut [u16]) -> Result<()>,
) -> Result<usize> {
    let words = page_bytes / size_of::<u16>();
    let mut packed = 0;
    for (&entry, pointer) in places.iter().zip(&mut pointers[..places.len()]) {
        *pointer = if let Some(place) = entry {
            let start = packed * words;
            read(place, &mut out[start..start + words])?;
            packed += 1;
            base + (start * size_of::<u16>()) as u64
        } else {
            0
        };
    }
    Ok(packed)
}

#[test]
fn sparse_batch_compacts_payload_and_clears_holes_on_stage_reuse() -> Result<()> {
    use Location::Ram;
    let mut table = [u64::MAX; FETCH_PAGES];
    let mut data = [0xffff; FETCH_PAGES * 4];
    let fill = |place, out: &mut [u16]| -> Result<()> {
        let Ram(value) = place else {
            panic!("wrong tier")
        };
        out.fill(value as u16);
        Ok(())
    };
    let places = [None, Some(Ram(0x1234)), None, Some(Ram(0xabcd))];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        2
    );
    assert_eq!(&table[..4], &[0, 1024, 0, 1032]);
    assert_eq!(
        &data[..12],
        &[
            0x1234, 0x1234, 0x1234, 0x1234, 0xabcd, 0xabcd, 0xabcd, 0xabcd, 0xffff, 0xffff, 0xffff,
            0xffff
        ]
    );
    let places = [Some(Ram(7)), None];
    assert_eq!(
        fill_batch(&places, &mut table, &mut data, 1024, 8, fill)?,
        1
    );
    assert_eq!(&table[..2], &[1024, 0]);
    assert_eq!(&data[..4], &[7; 4]);
    assert_eq!(
        fill_batch(
            &[None; FETCH_PAGES],
            &mut table,
            &mut data,
            1024,
            8,
            |_, _| panic!("read a hole")
        )?,
        0
    );
    assert_eq!(table, [0; FETCH_PAGES]);
    Ok(())
}

#[test]
fn backing_moves_from_ram_to_private_file_without_reencoding() -> Result<()> {
    let dir = std::env::temp_dir();
    let mut store = Backing::new(8, 8, 16, Some(dir));
    let mut receipts = Vec::new();
    for input in [
        [0xffff, 0x7e00, 0xa111, 0xbb33],
        [0xad01, 0x4321, 0x9012, 0x0987],
        [0, 1, 2, 3],
    ] {
        store.reserve()?;
        receipts.push((store.append(&input)?, input));
    }
    assert!(matches!(receipts[0].0, Location::Ram(0)));
    assert!(matches!(receipts[1].0, Location::File(0)));
    assert!(matches!(receipts[2].0, Location::File(8)));
    assert!(store.reserve().is_err());
    assert_eq!(store.bytes(), [8, 16]);
    for (place, input) in receipts.into_iter().rev() {
        let mut words = [0; 4];
        store.read(place, &mut words)?;
        assert_eq!(words, input);
    }
    Ok(())
}
