use super::super::model::E;
use super::*;

pub(crate) struct AdapterKernels {
    pub(crate) payload: Buffer<u8>,
    pub(crate) embed: Function,
    pub(crate) embed_iq4_xs: Function,
    pub(crate) lora_a: Function,
    pub(crate) lora_b: Function,
    pub(crate) output: Function,
    pub(crate) ctrl_gf: Function,
}

#[repr(C)]
pub(crate) struct Embed {
    pub emb_lo: u32,
    pub emb_hi: u32,
    pub row_bytes: u32,
    pub norm_off: u32,
    pub out_off: u32,
    pub token: u32,
    pub channel: u32,
    pub ch_emb_off: u32,
    pub delta_off: u32,
    pub eps: f32,
}
#[repr(C)]
pub(crate) struct Lora {
    pub a_off: u32,
    pub b_off: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub rank: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub tmp_off: u32,
    pub flags: u32,
    pub scale: f32,
}
#[repr(C)]
pub(crate) struct Output {
    pub fin_off: u32,
    pub out_half_off: u32,
    pub channel: u32,
    pub output_slot: u32,
    pub out_ch_emb_off: u32,
    pub head_rank: u32,
    pub head_w1_off: u32,
    pub head_b1_off: u32,
    pub head_w2_off: u32,
}
#[repr(C)]
pub(crate) struct CtrlGf {
    pub gain_w: u32,
    pub forget_w: u32,
    pub gh_off: u32,
    pub tmp_gain_off: u32,
    pub tmp_forget_off: u32,
    pub gain_b_off: u32,
    pub forget_b_off: u32,
    pub rank: u32,
    pub u_off: u32,
    pub m_off: u32,
    pub raw_off: u32,
}
// Only 32-bit POD fields, with matching layouts in multistream.hip.
unsafe impl crate::driver::DeviceRepr for Embed {}
unsafe impl crate::driver::DeviceRepr for Lora {}
unsafe impl crate::driver::DeviceRepr for Output {}
unsafe impl crate::driver::DeviceRepr for CtrlGf {}

const _: () = {
    assert!(size_of::<Embed>() == 40);
    assert!(size_of::<Lora>() == 40);
    assert!(size_of::<Output>() == 36);
    assert!(size_of::<CtrlGf>() == 44);
};

impl AdapterKernels {
    pub(crate) fn load(stream: &Arc<Stream>, payload: &[u8]) -> Result<Self> {
        let module = crate::driver::load_module(
            stream.context(),
            include_bytes!(concat!(env!("OUT_DIR"), "/multistream.module")),
        )?;
        let payload: &[u8] = if payload.is_empty() { &[0] } else { payload };
        Ok(Self {
            payload: stream.clone_htod(payload)?,
            embed: module.load_function("k_ms_embed")?,
            embed_iq4_xs: module.load_function("k_ms_embed_iq4_xs")?,
            lora_a: module.load_function("k_ms_lora_a")?,
            lora_b: module.load_function("k_ms_lora_b")?,
            output: module.load_function("k_ms_out_prep")?,
            ctrl_gf: module.load_function("k_ms_ctrl_gf")?,
        })
    }
}

impl Device {
    pub(crate) fn ms_hidden(&self, start: usize) -> Result<Vec<f32>> {
        self.ms_read_act(start, E)
    }

    pub(crate) fn ms_read_act(&self, start: usize, len: usize) -> Result<Vec<f32>> {
        let mut result = vec![0.0; len];
        self.stream
            .memcpy_dtoh(&self.act.slice(start..start + len), &mut result)?;
        self.stream.synchronize()?;
        Ok(result)
    }
}
