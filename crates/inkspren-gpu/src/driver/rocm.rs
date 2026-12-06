use super::*;
use rocmrc::hip::{result, sys};

/// A device pointer as the integer address the launch ABI takes.
pub(crate) fn address(pointer: sys::hipDeviceptr_t) -> u64 {
    pointer as u64
}
pub(crate) use rocmrc::{
    DevicePtr, DevicePtrMut, DeviceRepr, HipContext as Context, HipError as Error,
    HipFunction as Function, HipModule as Module, HipSlice as Buffer, HipStream as Stream,
    LaunchConfig, PinnedHostSlice as HostBuffer, PushKernelArg, ValidAsZeroBits,
};
pub(crate) use rocmrc::{HostSlice, SyncOnDrop};

pub(crate) const BACKEND_NAME: &str = "ROCm";
type RawStatus = sys::hipError_t;
pub(crate) const OOM_STATUS: RawStatus = sys::hipError_t::hipErrorOutOfMemory;
#[cfg(test)]
pub(crate) const INVALID_VALUE_STATUS: RawStatus = sys::hipError_t::hipErrorInvalidValue;
#[cfg(test)]
pub(crate) const ILLEGAL_ADDRESS_STATUS: RawStatus = sys::hipError_t::hipErrorIllegalAddress;

#[cfg(feature = "serve")]
pub(crate) fn context_lost(error: &Error) -> bool {
    matches!(
        error.0,
        RawStatus::hipErrorIllegalAddress
            | RawStatus::hipErrorLaunchTimeOut
            | RawStatus::hipErrorContextIsDestroyed
            | RawStatus::hipErrorAssert
            | RawStatus::hipErrorLaunchFailure
    )
}

pub(crate) fn check_before_alloc(ctx: &Context) -> Result<(), Error> {
    ctx.check_err()?;
    unsafe { sys::hipPeekAtLastError().result() }
}

pub(crate) fn acknowledge_oom(ctx: &Context) -> Result<(), Error> {
    let peek = unsafe { sys::hipPeekAtLastError() };
    if peek == OOM_STATUS {
        let taken = unsafe { sys::hipGetLastError() };
        if taken != OOM_STATUS {
            taken.result()?;
        }
    } else {
        peek.result()?;
    }
    ctx.check_err()
}

pub(crate) fn malloc_sync(bytes: usize) -> std::result::Result<u64, Error> {
    result::malloc_sync(bytes)
}

pub(crate) fn free_sync(raw: u64) -> std::result::Result<(), Error> {
    result::free_sync(raw)
}

pub(crate) fn malloc_async(stream: &Stream, bytes: usize) -> std::result::Result<u64, Error> {
    result::malloc_async(bytes, stream.hip_stream())
}

pub(crate) fn free_async(stream: &Stream, raw: u64) -> std::result::Result<(), Error> {
    result::free_async(raw, stream.hip_stream())
}

pub(crate) unsafe fn upgrade_ptr<T>(
    stream: &Arc<Stream>,
    raw: u64,
    len: usize,
) -> std::result::Result<Buffer<T>, Error> {
    unsafe { stream.upgrade_device_ptr(raw as sys::hipDeviceptr_t, len) }
}

pub(crate) fn leak_slice<T>(slice: Buffer<T>) -> u64 {
    let (raw, _) = slice.leak();
    raw as u64
}

pub(crate) fn bind_stream_device(stream: &Stream) -> std::result::Result<(), Error> {
    result::device::set_device(stream.context().ordinal() as i32)
}

pub(crate) fn sync_raw_stream(stream: &Stream) -> std::result::Result<(), Error> {
    result::stream::synchronize(stream.hip_stream())
}

fn hsaco_tag_for(ctx: &Context) -> rocmrc::hiprtc::GfxVersion {
    // rocmrc 0.5.1's GfxVersion enum omits gfx1151, while HipContext::load_module ignores the
    // tag and compile_hsaco_with_opts honors explicit CompileOptions::arch.
    ctx.gfx_version()
        .unwrap_or(rocmrc::hiprtc::GfxVersion::Gfx1100)
}

pub(crate) fn load_module(
    ctx: &Arc<Context>,
    bytes: &[u8],
) -> std::result::Result<Arc<Module>, Error> {
    ctx.load_module(rocmrc::hiprtc::Hsaco::from_binary(
        bytes.to_vec(),
        hsaco_tag_for(ctx),
    ))
}

#[cfg(test)]
pub(crate) fn compile_module(ctx: &Arc<Context>, source: &str) -> crate::Result<Arc<Module>> {
    use smol_str::ToSmolStr;

    let arch = ctx.gfx_arch()?;
    let base_arch = arch.split(':').next().unwrap_or(&arch).to_string();
    let opts = rocmrc::hiprtc::CompileOptions {
        arch: Some(base_arch),
        ..Default::default()
    };
    let hsaco = rocmrc::hiprtc::compile_hsaco_with_opts(source, hsaco_tag_for(ctx), opts).map_err(
        |err| crate::GpuErrorKind::KernelCompile {
            detail: err.to_smolstr(),
        },
    )?;
    Ok(ctx.load_module(hsaco)?)
}

pub(crate) unsafe fn alloc_pinned<T: DeviceRepr>(
    ctx: &Arc<Context>,
    len: usize,
) -> std::result::Result<HostBuffer<T>, Error> {
    unsafe { ctx.alloc_pinned(len) }
}

/// Page-locked host memory with the normal cached mapping, for rows the CPU reads back.
/// rocmrc's [`HostBuffer`] is write-combined: fast to upload, slow to scan.
pub(crate) struct ReadBack<T> {
    ptr: *mut T,
    len: usize,
    event: rocmrc::HipEvent,
}

unsafe impl<T: Send> Send for ReadBack<T> {}
unsafe impl<T: Sync> Sync for ReadBack<T> {}

impl<T> Drop for ReadBack<T> {
    fn drop(&mut self) {
        let ctx = rocmrc::HipEvent::context(&self.event).clone();
        ctx.record_err(self.event.synchronize());
        ctx.record_err(result::free_host(self.ptr.cast()));
    }
}

impl<T: rocmrc::ValidAsZeroBits> ReadBack<T> {
    /// # Safety
    /// All DMA into this buffer must have completed before borrowing it.
    pub unsafe fn completed_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T> AsMut<Self> for ReadBack<T> {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

impl<T> rocmrc::HostSlice<T> for ReadBack<T> {
    fn len(&self) -> usize {
        self.len
    }

    unsafe fn stream_synced_slice<'a>(&'a self, stream: &'a Stream) -> (&'a [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }

    unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Stream,
    ) -> (&'a mut [T], SyncOnDrop<'a>) {
        stream.context().record_err(stream.wait(&self.event));
        (
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) },
            SyncOnDrop::Record(Some((&self.event, stream))),
        )
    }
}

/// Zeroed [`ReadBack`] rows: what a selection lands in before its first copy.
pub(crate) fn read_back<T: rocmrc::DeviceRepr + rocmrc::ValidAsZeroBits>(
    stream: &Stream,
    len: usize,
) -> std::result::Result<ReadBack<T>, Error> {
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    // hipHostMallocDefault: cached. hipEventBlockingSync: a host wait sleeps instead of spinning.
    let ptr = result::malloc_host(len * std::mem::size_of::<T>(), 0)?.cast::<T>();
    assert!(!ptr.is_null());
    let event = ctx.new_event(Some(0x1))?;
    let buffer = ReadBack { ptr, len, event };
    unsafe { std::ptr::write_bytes(ptr, 0, len) };
    Ok(buffer)
}

pub(crate) fn device_ordinal() -> crate::Result<usize> {
    Ok(std::env::var("INK_ROCM_DEVICE")
        .ok()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(0))
}

const COMPILED_ROCM_ARCH: &str = env!("INK_ROCM_ARCH");

/// Wave32 ROCm targets that have been directly validated (here or upstream).
/// Any other compiled target in `SUPPORTED_ROCM_ARCHS` runs with a startup warning.
const VALIDATED_ROCM_ARCHS: &[&str] = &[
    "gfx1201", // RX 9070 / 9070 XT (RDNA 4, validated locally)
    "gfx1151", // Strix Halo / Ryzen AI Max (RDNA 3.5, validated upstream)
    "gfx1030", // RX 6800 / 6900 XT (RDNA 2, validated locally)
];

fn arch_base(device_arch: &str) -> Option<&str> {
    device_arch.split(':').next().filter(|s| !s.is_empty())
}

fn arch_matches_compiled(device_arch: &str, compiled_list: &str) -> bool {
    let Some(base) = arch_base(device_arch) else {
        return false;
    };
    compiled_list
        .split(',')
        .map(str::trim)
        .any(|target| !target.is_empty() && target == base)
}

fn is_validated_rocm_arch(device_arch: &str) -> bool {
    arch_base(device_arch).is_some_and(|base| VALIDATED_ROCM_ARCHS.contains(&base))
}

/// Returns true when WMMA kernels should be dispatched. Enabled by default on all
/// supported Wave32 RDNA targets (hardware WMMA on `gfx11*`/`gfx12*`, and the Wave32
/// `v_dot4_i32_i8` / `v_dot2_f32_f16` WMMA fallback on `gfx10*`, which is ~3.6x faster
/// than the non-WMMA vector prefill path). Override with `INK_FORCE_WMMA=0|1`.
pub(crate) fn has_wmma(_ctx: &Context) -> bool {
    if let Some(v) = std::env::var_os("INK_FORCE_WMMA") {
        if v == "0" {
            return false;
        }
        if v == "1" {
            return true;
        }
    }
    true
}

fn pci_sysfs_path(domain: i32, bus: i32, device: i32) -> PathBuf {
    PathBuf::from(format!(
        "/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.0"
    ))
}

fn sysfs_read_usize(sysfs: &Path, name: &str) -> crate::Result<usize> {
    Ok(std::fs::read_to_string(sysfs.join(name))?.trim().parse()?)
}

fn sysfs_free_pool(sysfs: &Path, pool: &str) -> crate::Result<usize> {
    let total = sysfs_read_usize(sysfs, &format!("mem_info_{pool}_total"))?;
    let used = sysfs_read_usize(sysfs, &format!("mem_info_{pool}_used"))?;
    Ok(total.saturating_sub(used))
}

fn proc_mem_available_usize() -> Option<usize> {
    host_mem_available_bytes()
        .ok()
        .and_then(|bytes| usize::try_from(bytes).ok())
}

fn apu_effective_free(
    hip_free: usize,
    hip_total: usize,
    vram_total: usize,
    gtt_free: usize,
    mem_available: Option<usize>,
) -> (usize, usize) {
    let apu_free = mem_available.map_or(gtt_free, |avail| gtt_free.min(avail));
    // On integrated APUs with a small BIOS UMA carveout (e.g. 512 MiB on Strix Halo),
    // hipMemGetInfo may report only that carveout instead of the full unified GTT pool.
    let effective_hip_free = if hip_total > vram_total.saturating_mul(2) {
        hip_free.min(apu_free)
    } else {
        apu_free
    };
    (effective_hip_free, apu_free)
}

fn resolve_device_free(
    hip_free: usize,
    hip_total: usize,
    integrated: bool,
    sysfs: &Path,
) -> crate::Result<(usize, usize)> {
    if !integrated {
        let vram_free = sysfs_free_pool(sysfs, "vram")?;
        // HIP can report substantially more free memory than the desktop has left on the card.
        return Ok((hip_free, vram_free));
    }
    let gtt_free = sysfs_free_pool(sysfs, "gtt")?;
    let vram_total = sysfs_read_usize(sysfs, "mem_info_vram_total").unwrap_or(0);
    Ok(apu_effective_free(
        hip_free,
        hip_total,
        vram_total,
        gtt_free,
        proc_mem_available_usize(),
    ))
}

pub(crate) fn validate_device(ctx: &Arc<Context>) -> crate::Result<PathBuf> {
    let arch = ctx.gfx_arch()?;
    let props = ctx.properties()?;
    if !arch_matches_compiled(&arch, COMPILED_ROCM_ARCH) || props.warpSize != 32 {
        return Err(crate::GpuErrorKind::UnsupportedDevice {
            arch: arch.into(),
            warp_size: props.warpSize,
            required: concat!(env!("INK_ROCM_ARCH"), " wave32"),
        }
        .into());
    }
    if !is_validated_rocm_arch(&arch) {
        let base = arch_base(&arch).unwrap_or(&arch);
        eprintln!(
            "[inkspren] WARNING: ROCm GPU target '{base}' is enabled but UNTESTED \
             (validated targets: {}). Please verify outputs and report issues.",
            VALIDATED_ROCM_ARCHS.join(", ")
        );
    }
    Ok(pci_sysfs_path(
        props.pciDomainID,
        props.pciBusID,
        props.pciDeviceID,
    ))
}

pub(crate) fn device_free(ctx: &Context, sysfs: &Path) -> crate::Result<(usize, usize)> {
    let (hip_free, hip_total) = ctx.mem_get_info()?;
    let integrated = ctx.attribute(sys::hipDeviceAttribute_t::hipDeviceAttributeIntegrated)? != 0;
    resolve_device_free(hip_free, hip_total, integrated, sysfs)
}

pub(crate) fn available_vram_bytes() -> Option<u64> {
    let ordinal = device_ordinal().ok()?;
    let ctx = Context::new(ordinal).ok()?;
    let (hip_free, hip_total) = ctx.mem_get_info().ok()?;
    let Ok(props) = ctx.properties() else {
        return Some(hip_free as u64);
    };
    let integrated = props.integrated != 0;
    let sysfs = pci_sysfs_path(props.pciDomainID, props.pciBusID, props.pciDeviceID);
    let free = match resolve_device_free(hip_free, hip_total, integrated, &sysfs) {
        Ok((effective_hip_free, sysfs_free)) => effective_hip_free.min(sysfs_free),
        Err(_) if integrated => {
            proc_mem_available_usize().map_or(hip_free, |avail| hip_free.min(avail))
        }
        Err(_) => hip_free,
    };
    Some(free as u64)
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn raw_stream_ptr(stream: &Stream) -> *mut c_void {
    stream.hip_stream().cast()
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn raw_event_ptr(event: &Event) -> *mut c_void {
    event.hip_event().cast()
}

#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(crate) fn event_is_complete(event: &Event) -> std::result::Result<bool, Error> {
    event.is_complete()
}

pub(crate) type RawGraph = sys::hipGraph_t;
pub(crate) type RawGraphExec = sys::hipGraphExec_t;
pub(crate) type RawGraphNode = sys::hipGraphNode_t;

/// Capture only the owning stream. rocmrc otherwise inserts redundant waits
/// on events recorded before this capture. Existing buffer events keep their
/// normal lifetimes; no allocations or other streams participate in capture.
#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn without_capture_waits<R>(stream: &Stream, f: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a Context);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            // Only settings for future allocations and automatic waits change.
            unsafe { self.0.enable_event_tracking() };
        }
    }
    let ctx = stream.context();
    let _restore = ctx.is_event_tracking().then(|| {
        // All recorded operations read/write buffers owned by this same stream.
        unsafe { ctx.disable_event_tracking() };
        Restore(ctx)
    });
    f()
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn begin_graph_capture(stream: &Stream) -> Result<(), Error> {
    stream.begin_capture(sys::hipStreamCaptureMode::hipStreamCaptureModeThreadLocal)
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn end_graph_capture(stream: &Stream) -> Result<RawGraph, Error> {
    unsafe { result::stream::end_capture(stream.hip_stream()) }
}

#[cfg(all(feature = "rocm", feature = "iq3"))]
pub(crate) fn graph_nodes(graph: RawGraph) -> Result<usize, Error> {
    let mut nodes = 0;
    unsafe { sys::hipGraphGetNodes(graph, std::ptr::null_mut(), &mut nodes).result()? };
    Ok(nodes)
}

pub(crate) fn new_graph() -> Result<RawGraph, Error> {
    let mut graph = std::ptr::null_mut();
    unsafe {
        sys::hipGraphCreate(&mut graph, 0).result()?;
    }
    Ok(graph)
}

pub(crate) unsafe fn add_graph_node(
    graph: RawGraph,
    prev: &[RawGraphNode],
    function: &Function,
    config: LaunchConfig,
    params: &mut [*mut c_void],
) -> Result<RawGraphNode, Error> {
    let dims = |(x, y, z)| sys::dim3 { x, y, z };
    let node = sys::hipKernelNodeParams {
        func: function.hip_function().cast(),
        gridDim: dims(config.grid_dim),
        blockDim: dims(config.block_dim),
        sharedMemBytes: config.shared_mem_bytes,
        kernelParams: params.as_mut_ptr(),
        extra: std::ptr::null_mut(),
    };
    let mut out = std::ptr::null_mut();
    unsafe {
        sys::hipGraphAddKernelNode(&mut out, graph, prev.as_ptr(), prev.len(), &node).result()?;
    }
    Ok(out)
}

pub(crate) unsafe fn instantiate_graph(graph: RawGraph) -> Result<RawGraphExec, Error> {
    let mut exec = std::ptr::null_mut();
    unsafe {
        sys::hipGraphInstantiateWithFlags(&mut exec, graph, 0).result()?;
    }
    Ok(exec)
}

pub(crate) unsafe fn launch_graph(exec: RawGraphExec, stream: &Stream) -> Result<(), Error> {
    unsafe { result::graph::launch(exec, stream.hip_stream()) }
}
pub(crate) unsafe fn destroy_graph(graph: RawGraph) -> Result<(), Error> {
    unsafe { result::graph::destroy(graph) }
}
pub(crate) unsafe fn destroy_graph_exec(exec: RawGraphExec) -> Result<(), Error> {
    unsafe { result::graph::exec_destroy(exec) }
}

#[cfg(any(test, all(feature = "rocm", feature = "iq3")))]
pub(crate) use rocmrc::HipEvent as Event;

pub(crate) fn new_context(ordinal: usize) -> Result<Arc<Context>, Error> {
    let ctx = Context::new(ordinal)?;
    Ok(ctx)
}

#[allow(dead_code)]
pub(crate) const Q4_FEATURE_ERROR: &str =
    "Q4_K_M requires a build with --features rocm-q4 (or default features)";
#[allow(dead_code)]
pub(crate) const IQ3_FEATURE_ERROR: &str =
    "IQ3 requires a build with --features rocm-iq3 (or default features)";

#[cfg(test)]
mod unit_tests {
    use super::{apu_effective_free, arch_matches_compiled};

    #[test]
    fn arch_matches_single_and_multi_target_lists() {
        assert!(arch_matches_compiled("gfx1151", "gfx1151"));
        assert!(arch_matches_compiled("gfx1151:sramecc-:xnack-", "gfx1151"));
        assert!(arch_matches_compiled("gfx1151:xnack-", "gfx1201, gfx1151"));
        assert!(arch_matches_compiled("gfx1201", "gfx1201,gfx1151"));
        assert!(!arch_matches_compiled("gfx1151", "gfx1201"));
        assert!(!arch_matches_compiled("gfx1100", "gfx1201,gfx1151"));
        assert!(!arch_matches_compiled("", "gfx1151"));
        assert!(!arch_matches_compiled(":xnack-", "gfx1151"));
    }

    #[test]
    fn apu_free_handles_uma_carveout_and_unified_hip_reporting() {
        const MIB: usize = 1 << 20;
        const GIB: usize = 1 << 30;

        // Strix Halo 512 MiB UMA carveout reported by hipMemGetInfo -> ignore carveout, use min(gtt, MemAvailable).
        assert_eq!(
            apu_effective_free(31 * MIB, 512 * MIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (69 * GIB, 69 * GIB)
        );
        // Unified pool reported by hipMemGetInfo (> 2x vram_total), hip_free > apu_free -> clamp to apu_free.
        assert_eq!(
            apu_effective_free(90 * GIB, 125 * GIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (69 * GIB, 69 * GIB)
        );
        // Unified pool reported by hipMemGetInfo, hip_free < apu_free -> keep hip_free as lower bound.
        assert_eq!(
            apu_effective_free(40 * GIB, 125 * GIB, 512 * MIB, 91 * GIB, Some(69 * GIB)),
            (40 * GIB, 69 * GIB)
        );
        // Missing /proc/meminfo falls back to gtt_free.
        assert_eq!(
            apu_effective_free(31 * MIB, 512 * MIB, 512 * MIB, 91 * GIB, None),
            (91 * GIB, 91 * GIB)
        );
    }
}
