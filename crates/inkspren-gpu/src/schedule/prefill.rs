pub use inkspren_core::GpuProfile as Profile;

pub(crate) fn resolve_profile(profile: Profile, reference_wide: bool) -> PrefillPolicy {
    match profile {
        Profile::Fast | Profile::Ws3p => PrefillPolicy::Fast,
        Profile::Reference if reference_wide => PrefillPolicy::ReferenceWide,
        Profile::Reference => PrefillPolicy::Reference,
    }
}

#[cfg(feature = "iq3")]
pub(crate) fn iq3_switch(value: Option<&std::ffi::OsStr>, default: bool) -> bool {
    value.map_or(default, |value| value == "1")
}

pub(crate) const ATTENTION_PREFILL_WIDTH: usize = 128;
pub(crate) const FAST_PREFILL_WIDTH: usize = 256;
const MIN_WIDE: usize = 512;
pub(crate) const MAX_WIDE: usize = 8192;

pub(crate) fn transient_widths(
    new_ids: usize,
    spare: usize,
    bytes: impl Fn(usize) -> usize,
) -> impl Iterator<Item = usize> {
    let unit = ATTENTION_PREFILL_WIDTH;
    let requested = new_ids.min(MAX_WIDE).div_ceil(unit);
    let preferred = (MIN_WIDE / unit..=requested)
        .rev()
        .find(|&units| bytes(units * unit) <= spare);
    preferred
        .into_iter()
        .flat_map(move |units| [units, units / 2])
        .map(move |units| units * unit)
        .filter(|&width| width >= MIN_WIDE)
}

#[test]
fn transient_width_respects_new_ids_and_live_spare() {
    let bytes = |width| width * 17 + 23;
    let choices = |ids, free| transient_widths(ids, free, bytes).collect::<Vec<_>>();
    assert_eq!(choices(7702, bytes(4096)), [4096, 2048]);
    assert_eq!(choices(7702, bytes(4096) - 1), [3968, 1920]);
    assert_eq!(choices(2611, bytes(2190)), [2176, 1024]);
    assert_eq!(choices(2611, bytes(4096)), [2688, 1280]);
    assert!(choices(384, usize::MAX).is_empty());
    assert!(choices(7702, bytes(512) - 1).is_empty());
}

pub(crate) fn wide_prefill_eligible(policy: PrefillPolicy, new_ids: usize) -> bool {
    policy.is_fast() && new_ids > MIN_WIDE - ATTENTION_PREFILL_WIDTH
}

#[test]
fn transient_prefill_only_changes_long_fast_ranges() {
    use PrefillPolicy::{Fast, Reference};
    for (policy, ids, eligible) in [
        (Fast, 2611, true),
        (Fast, 384, false),
        (Reference, 7702, false),
    ] {
        assert_eq!(wide_prefill_eligible(policy, ids), eligible);
    }
}

pub(crate) fn check_cancelled(cancel: Option<&dyn Fn() -> bool>) -> crate::Result<()> {
    if cancel.is_some_and(|cancel| cancel()) {
        return Err(crate::ScheduleError::Cancelled.into());
    }
    Ok(())
}

pub(crate) fn checkpoint(
    stream: &crate::driver::Stream,
    cancel: Option<&dyn Fn() -> bool>,
) -> crate::Result<()> {
    checkpoint_after(|| stream.synchronize(), cancel)
}

fn checkpoint_after(
    fence: impl FnOnce() -> Result<(), crate::driver::Error>,
    cancel: Option<&dyn Fn() -> bool>,
) -> crate::Result<()> {
    if cancel.is_some() {
        crate::driver::guard_cleanup(fence())?;
    }
    check_cancelled(cancel)
}

#[cfg(all(test, feature = "serve"))]
#[test]
fn segment_fence_poison_precedes_cancellation() {
    use crate::driver;
    use inkspren_serve::{run_worker, QueueLimits, Sampling};
    use std::{cell::Cell, process::Command};

    const CHILD: &str = "INK_TEST_SEGMENT_FENCE";
    if std::env::var_os(CHILD).is_some() {
        run_worker(
            0,
            QueueLimits::new(1, 4096).unwrap(),
            Sampling::default(),
            |_worker| {
                let _ = checkpoint_after(
                    || Err(driver::Error(driver::ILLEGAL_ADDRESS_STATUS)),
                    Some(&|| panic!("client cancellation hid a failed segment fence")),
                );
                panic!("worker survived context loss");
            },
        ).unwrap();
        return;
    }
    let fenced = Cell::new(false);
    let result = checkpoint_after(|| { fenced.set(true); Ok(()) }, Some(&|| {
        assert!(fenced.get());
        true
    }));
    assert!(result.unwrap_err().is_cancelled());
    let path = module_path!().split_once("::").unwrap().1;
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--nocapture", "--exact", &format!("{path}::segment_fence_poison_precedes_cancellation")])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(child.status.code(), Some(70), "{child:?}");
    assert!(String::from_utf8_lossy(&child.stderr).contains("fatal Messages worker failure"));
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillPolicy {
    #[default]
    Reference,
    ReferenceWide,
    Fast,
}

impl PrefillPolicy {
    pub(crate) fn width(self) -> usize {
        match self {
            Self::Reference => crate::BASE_PREFILL_WIDTH,
            Self::ReferenceWide => 32,
            Self::Fast => FAST_PREFILL_WIDTH,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Reference | Self::ReferenceWide => "reference",
        }
    }

    pub(crate) fn is_fast(self) -> bool {
        self == Self::Fast
    }
    pub(crate) fn batches_experts(self) -> bool {
        self != Self::Reference
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_commands_default_to_fast_and_accept_explicit_reference() {
        for command in ["run", "chat", "bench", "check"] {
            assert_eq!(Profile::select(command, None), Profile::Fast);
            assert_eq!(
                Profile::select(command, Some(Profile::Reference)),
                Profile::Reference
            );
            assert_eq!(Profile::select(command, Some(Profile::Fast)), Profile::Fast);
        }
        #[cfg(feature = "serve")]
        {
            assert_eq!(Profile::select("serve", None), Profile::Fast);
            assert_eq!(
                Profile::select("serve", Some(Profile::Reference)),
                Profile::Reference
            );
        }
    }
}
