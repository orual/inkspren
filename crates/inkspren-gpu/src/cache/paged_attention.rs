use crate::model::abi::{Argument, AttnArgs};
use crate::model::{HD, NH, NKV};

pub(crate) const PAGE_ROWS: usize = 1024;
pub(crate) const MAX_QUERIES: usize = 128;
pub(crate) const SPLITS: usize = 8;
pub(crate) const WINDOW_PAGES: usize = 64;
pub(crate) const FOLD_GROUPS: usize = NH * SPLITS;
pub(crate) const STATE_WORDS: usize = FOLD_GROUPS * (HD + 2);

// The kernel argument pack is four-byte aligned. Encode wide device-word offsets
// without introducing padding or confusing them with absolute token positions.
fn wide_words(n: usize) -> [u32; 2] {
    [n as u32, (n >> 32) as u32]
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct HistoryTile {
    start: u32,
    rows: u32,
    k_base: [u32; 2],
    v_base: [u32; 2],
    row_stride: u32,
    head_stride: [u32; 2],
}

impl HistoryTile {
    pub(crate) fn prefix(
        start: usize,
        rows: usize,
        k_base: usize,
        v_base: usize,
        head_stride: usize,
        vector_words: usize,
    ) -> Self {
        Self {
            start: start as u32,
            rows: rows as u32,
            k_base: wide_words(k_base),
            v_base: wide_words(v_base),
            row_stride: vector_words as u32,
            head_stride: wide_words(head_stride),
        }
    }

    pub(crate) fn packed(start: usize, rows: usize, vector_words: usize) -> Self {
        Self {
            start: start as u32,
            rows: rows as u32,
            k_base: [0; 2],
            v_base: wide_words(NKV * vector_words),
            row_stride: (2 * NKV * vector_words) as u32,
            head_stride: wide_words(vector_words),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PagedArgs {
    attn: AttnArgs,
    arena_base: u32,
    arena_stride: u32,
    tokens: u32,
    tile: HistoryTile,
    initialize: u32,
    tau: [f32; MAX_QUERIES],
}
const _: () = {
    assert!(size_of::<HistoryTile>() == 36 && align_of::<HistoryTile>() == 4);
    assert!(size_of::<PagedArgs>() == 700 && align_of::<PagedArgs>() == 4);
    assert!(std::mem::offset_of!(PagedArgs, tau) == 188);
};
// The C ABI contains only initialized 32-bit words and no pointer fields.
unsafe impl Argument for PagedArgs {}

impl PagedArgs {
    pub(crate) fn new(attn: AttnArgs, arena_base: u32, arena_stride: u32, tau: &[f32]) -> Self {
        assert!(!tau.is_empty() && tau.len() <= MAX_QUERIES);
        debug_assert!(attn.pos.checked_add(tau.len() as u32).is_some());
        let mut per_query = [0.; MAX_QUERIES];
        per_query[..tau.len()].copy_from_slice(tau);
        Self {
            attn,
            arena_base,
            arena_stride,
            tokens: tau.len() as u32,
            tile: HistoryTile::default(),
            initialize: 0,
            tau: per_query,
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn new_wide(
        attn: AttnArgs,
        arena_base: u32,
        arena_stride: u32,
        tokens: usize,
        log_alpha: f32,
        log_floor: f32,
    ) -> Self {
        assert!(tokens > MAX_QUERIES);
        debug_assert!(attn.pos.checked_add(tokens as u32).is_some());
        let mut per_query = [0.; MAX_QUERIES];
        per_query[0] = log_alpha;
        per_query[1] = log_floor;
        Self {
            attn,
            arena_base,
            arena_stride,
            tokens: tokens as u32,
            tile: HistoryTile::default(),
            initialize: 0,
            tau: per_query,
        }
    }

    pub(crate) fn history(self, tile: HistoryTile, initialize: bool) -> Self {
        debug_assert!((1..=PAGE_ROWS as u32).contains(&tile.rows));
        debug_assert!(tile
            .start
            .checked_add(tile.rows)
            .is_some_and(|end| end <= self.attn.pos));
        Self {
            tile,
            initialize: u32::from(initialize),
            ..self
        }
    }

    pub(crate) fn current(self, initialize: bool) -> Self {
        Self {
            initialize: u32::from(initialize),
            ..self
        }
    }

    pub(crate) fn commit_recent(self, tile: HistoryTile) -> Self {
        Self { tile, ..self }
    }

    pub(crate) fn pack(self, word_offset: usize) -> Self {
        Self {
            tile: HistoryTile {
                k_base: wide_words(word_offset),
                ..self.tile
            },
            ..self
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MultiArgs {
    chunk: PagedArgs,
    prefix: HistoryTile,
    first: u32,
    count: u32,
    table_offset: u32,
}
const _: () = assert!(size_of::<MultiArgs>() == 748 && align_of::<MultiArgs>() == 4);
unsafe impl Argument for MultiArgs {}

impl MultiArgs {
    pub(crate) fn new(
        chunk: PagedArgs,
        prefix_rows: usize,
        prefix: HistoryTile,
        first: usize,
        count: usize,
        table_offset: usize,
    ) -> Self {
        debug_assert_eq!(chunk.tokens, 1);
        debug_assert_eq!((prefix.start, prefix.rows as usize), (0, prefix_rows));
        debug_assert!(prefix_rows <= chunk.attn.pos as usize);
        debug_assert!((1..=WINDOW_PAGES).contains(&count));
        debug_assert!(
            first + count
                <= prefix_rows.div_ceil(PAGE_ROWS)
                    + (chunk.attn.pos as usize - prefix_rows).div_ceil(PAGE_ROWS)
        );
        Self {
            chunk,
            prefix,
            first: first as u32,
            count: count as u32,
            table_offset: table_offset as u32,
        }
    }
}

pub(crate) fn windows(pages: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..pages)
        .step_by(WINDOW_PAGES)
        .map(move |first| (first, (pages - first).min(WINDOW_PAGES)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_keep_chronology_and_bound_workspace() {
        for pages in [0, 1, 2, 63, 64, 65, 127, 128, 129, 1024] {
            let keys: Vec<_> = windows(pages)
                .flat_map(|(first, n)| first..first + n)
                .collect();
            assert_eq!(keys, (0..pages).collect::<Vec<_>>());
            assert!(windows(pages).all(|(_, n)| (1..=64).contains(&n)));
        }
        assert_eq!(windows(65).collect::<Vec<_>>(), [(0, 64), (64, 1)]);
    }

    #[test]
    fn large_absolute_history_does_not_narrow_device_words() {
        let pos = 200_003;
        let args = PagedArgs::new(
            AttnArgs {
                pos,
                ..AttnArgs::default()
            },
            4096,
            512,
            &[1.25],
        );
        let prefix =
            HistoryTile::prefix(0, 135_169, 0x1_0000_0400, 0x2_0000_0800, 0x3_0000_1000, HD);
        let multi = MultiArgs::new(args, 135_169, prefix, 128, 64, 17);
        assert_eq!(multi.prefix.k_base, [1024, 1]);
        assert_eq!(multi.prefix.v_base, [2048, 2]);
        assert_eq!(multi.prefix.head_stride, [4096, 3]);
        assert_eq!(multi.chunk.attn.pos, pos);
        let ragged = args.history(HistoryTile::packed(199_998, 5, HD), false);
        assert_eq!(ragged.tile.v_base, [1024, 0]);
        assert_eq!(ragged.tile.row_stride, 2048);
        assert_eq!(&ragged.tau[..2], &[1.25, 0.0]);
        assert_eq!(args.pack(0x2_0000_0300).tile.k_base, [768, 2]);
    }
}
