#![allow(dead_code)]
use std::ffi::c_void;

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct Bf16(pub u16);

impl Bf16 {
    #[inline]
    pub fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        let rounding = 0x7FFF + ((bits >> 16) & 1);
        Bf16(((bits.wrapping_add(rounding)) >> 16) as u16)
    }
    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

extern "C" {
    pub fn tm_init(fp8_scratch_mb: i32) -> i32;
    pub fn tm_has_fp8_tc() -> i32;
    pub fn tm_has_fp4_tc() -> i32;
    pub fn tm_sm_version() -> i32;
    pub fn tm_malloc(bytes: usize) -> *mut c_void;
    pub fn tm_free(p: *mut c_void);
    pub fn tm_host_alloc(bytes: usize) -> *mut c_void;
    pub fn tm_host_free(p: *mut c_void);
    pub fn tm_memset_zero(p: *mut c_void, bytes: usize) -> i32;
    pub fn tm_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn tm_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn tm_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn tm_sync() -> i32;
    pub fn tm_mem_info(free_b: *mut usize, total_b: *mut usize) -> i32;

    pub fn tm_gemm_bf16(
        trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32,
        alpha: f32, a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32,
        beta: f32, c: *mut Bf16, ldc: i32,
    ) -> i32;
    pub fn tm_gemm_bf16_to_f32(
        trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32,
        alpha: f32, a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32,
        beta: f32, c: *mut f32, ldc: i32,
    ) -> i32;
    pub fn tm_gemm_fp8_bf16(
        trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32,
        alpha: f32, a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32,
        beta: f32, c: *mut Bf16, ldc: i32,
    ) -> i32;
    pub fn tm_gemm_fp8_e5m2_bf16(
        trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32,
        alpha: f32, a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32,
        beta: f32, c: *mut Bf16, ldc: i32,
    ) -> i32;
    pub fn tm_gemm_fp8_e5m2_pair(
        m: i32, n_out: i32, k_in: i32,
        g: *const Bf16, w: *const Bf16, x: *const Bf16,
        dx_out: *mut Bf16, dw_out: *mut Bf16, dw_first: i32,
    ) -> i32;
    pub fn tm_gemm_bf16_x_fp8w(
        w_trans: i32, m: i32, n: i32, k: i32,
        alpha: f32, a_bf16: *const Bf16,
        w_fp8_u8: *const u8, w_scale_ptr: *const f32,
        beta: f32, c: *mut Bf16, ldc: i32, fallback_w_bf16: *mut Bf16,
    ) -> i32;
    pub fn tm_gemm_bf16_x_fp8w_pad(
        w_trans: i32, m: i32, n: i32, k: i32,
        alpha: f32, a_bf16: *const Bf16,
        w_fp8_u8: *const u8, w_scale_ptr: *const f32,
        c_out: *mut Bf16, c_pad_scratch: *mut Bf16, fallback_w_bf16: *mut Bf16,
    ) -> i32;

    pub fn tm_muon_accum_q8(
        g: *const Bf16, m_q: *mut i8, m_s: *mut Bf16,
        n: i64, beta: f32, is_first: i32, use_sr: i32, seed: u32,
    );
    pub fn tm_muon_dequant_q8(m_q: *const i8, m_s: *const Bf16, out: *mut Bf16, n: i64);
    pub fn tm_muon_ns5_bf16(
        u_inout: *mut Bf16, x_tmp: *mut Bf16, a_tmp: *mut Bf16, a2_tmp: *mut Bf16,
        batch: i32, rows: i32, cols: i32, steps: i32,
    ) -> i32;
    pub fn tm_normuon_bf16(
        u_inout: *mut Bf16, v_state: *mut f32,
        batch: i32, rows: i32, cols: i32, red_row: i32, v_stride: i32, v_off: i32, beta2: f32,
    );
    pub fn tm_sr_apply_bf16(
        p: *mut Bf16, u: *const Bf16, n: i64, lr: f32, wd: f32, scale: f32, seed: u32,
    );
    pub fn tm_sr_apply_fp8_experts(
        w_fp8_u8: *mut u8, w_scales: *mut f32, u: *const Bf16, tmp_amax: *mut f32,
        n_experts: i32, elems_per_exp: i64, lr: f32, wd: f32, rms_scale: f32, seed: u32,
    );
    pub fn tm_muon_dion_dequant_decay(
        m_q: *const i8, m_s: *mut Bf16, out: *mut Bf16,
        n_chunks: i32, chunk_elems: i64, slice_off: i64, slice_elems: i64, beta: f32,
    );
    pub fn tm_dion_apply_bf16(
        p: *mut Bf16, u: *const Bf16,
        n_chunks: i32, chunk_elems: i64, slice_off: i64, slice_elems: i64,
        lr: f32, wd_eff: f32, rms_scale: f32, seed: u32,
    );
    pub fn tm_dion_apply_fp8_experts(
        w_fp8_u8: *mut u8, w_scales: *mut f32, u: *const Bf16, tmp_amax: *mut f32,
        n_experts: i32, ch_pe: i32, chunk_elems: i64, slice_off: i64, slice_elems: i64,
        lr: f32, wd_eff: f32, rms_scale: f32, seed: u32,
    );
    pub fn tm_init_fp8_experts_from_bf16(
        src_bf16: *const Bf16, dst_fp8_u8: *mut u8, dst_scales: *mut f32, tmp_amax: *mut f32,
        n_experts: i32, elems_per_exp: i64,
    );

    pub fn tm_compact_adam_sr_bf16(
        p: *mut Bf16, g: *const Bf16, m: *mut Bf16, v: *mut Bf16,
        n: i64, lr: f32, wd: f32, inv_m: f32, inv_v: f32, lookahead: i32, seed: u32, grad_scale: f32,
    );
    pub fn tm_compact_adam_f32_grad(
        p: *mut Bf16, g: *const f32, m: *mut Bf16, v: *mut Bf16,
        n: i64, lr: f32, wd: f32, beta1: f32, beta2: f32, inv_m: f32, inv_v: f32,
        lookahead: i32, seed: u32, grad_scale: f32,
    );
    pub fn tm_sum_sq_bf16(x: *const Bf16, n: i64, acc: *mut f32);
    pub fn tm_sum_sq_f32(x: *const f32, n: i64, acc: *mut f32);

    pub fn tm_embed_fwd(ids: *const i32, tbl: *const Bf16, out: *mut Bf16, n: i32, d: i32);
    pub fn tm_embed_bwd(ids: *const i32, dout: *const Bf16, dtbl_f32: *mut f32, n: i32, d: i32);
    pub fn tm_add_bf16(a: *const Bf16, b: *const Bf16, out: *mut Bf16, n: i64);
    pub fn tm_rmsnorm_fwd(x: *const Bf16, w: *const Bf16, y: *mut Bf16, inv_rms: *mut f32, n: i32, d: i32);
    pub fn tm_rmsnorm_bwd(
        dy: *const Bf16, x: *const Bf16, w: *const Bf16, inv_rms: *const f32,
        dx_add: *mut Bf16, dw_acc: *mut f32, n: i32, d: i32, add_to_dx: i32,
    );
    pub fn tm_qkv_rope_qknorm_vresid_fwd(
        qkv: *const Bf16, q: *mut Bf16, k: *mut Bf16, v: *mut Bf16,
        v0_buf: *mut Bf16, v_lam_ptr: *const Bf16,
        h_n1: *const Bf16, v_gate_w: *const Bf16,
        q_inv_rms: *mut f32, k_inv_rms: *mut f32,
        b: i32, h: i32, t: i32, hd: i32, is_layer0: i32, use_qknorm: i32, use_vresid: i32, rope_base: f32,
    );
    pub fn tm_qkv_rope_qknorm_vresid_bwd(
        dq: *const Bf16, dk: *const Bf16, dv: *const Bf16,
        q_norm: *const Bf16, k_norm: *const Bf16,
        qkv_in: *const Bf16, v0_buf: *const Bf16, v_lam_ptr: *const Bf16,
        h_n1: *const Bf16, v_gate_w: *const Bf16,
        q_inv_rms: *const f32, k_inv_rms: *const f32,
        dqkv_out: *mut Bf16, dv0_acc: *mut f32, dv_lam_acc: *mut f32,
        dv_gate_acc: *mut f32, dh_n1_gate_acc: *mut f32,
        b: i32, h: i32, t: i32, hd: i32, is_layer0: i32, use_qknorm: i32, use_vresid: i32, rope_base: f32,
    );
    pub fn tm_add_hn1_gate_grad(dst: *mut Bf16, src32: *mut f32, n_tok: i32, d: i32);
    pub fn tm_attn_ogate_fwd(
        attn_o: *mut Bf16, h_n1: *const Bf16, ogate_w: *const Bf16, n_tok: i32, h: i32, hd: i32,
    );
    pub fn tm_attn_ogate_bwd(
        attn_o_inout: *mut Bf16, d_attn_o_inout: *mut Bf16,
        h_n1: *const Bf16, ogate_w: *const Bf16,
        d_ogate_acc: *mut f32, dh_n1_gate_acc: *mut f32, n_tok: i32, h: i32, hd: i32,
    );
    pub fn tm_flash_attn_fwd(
        q: *const Bf16, k: *const Bf16, v: *const Bf16,
        o_btd: *mut Bf16, lse: *mut f32, b: i32, h: i32, t: i32, hd: i32, scale_mult: f32,
    );
    pub fn tm_flash_attn_bwd(
        q: *const Bf16, k: *const Bf16, v: *const Bf16,
        o_btd: *const Bf16, do_btd: *const Bf16,
        lse: *const f32, d_tmp: *mut f32,
        dq: *mut Bf16, dk: *mut Bf16, dv: *mut Bf16,
        b: i32, h: i32, t: i32, hd: i32, scale_mult: f32,
    );
    pub fn tm_swiglu_fwd(gu: *const Bf16, z: *mut Bf16, n: i32, d_ff: i32);
    pub fn tm_swiglu_bwd(dz: *const Bf16, gu: *const Bf16, dgu: *mut Bf16, n: i32, d_ff: i32);
    pub fn tm_relu2_fwd(u: *const Bf16, z: *mut Bf16, n: i64);
    pub fn tm_relu2_bwd(dz: *const Bf16, u: *const Bf16, du: *mut Bf16, n: i64);
    pub fn tm_rmsnorm_noparam_fwd(x: *const Bf16, y: *mut Bf16, inv_rms: *mut f32, n: i32, d: i32);
    pub fn tm_rmsnorm_noparam_bwd(dy: *const Bf16, x: *const Bf16, inv_rms: *const f32, dx_out: *mut Bf16, n: i32, d: i32, add_to_dx: i32);
    pub fn tm_smear_fwd(
        x_in: *const Bf16, w24: *const Bf16, lam_p: *const Bf16,
        x_out: *mut Bf16, gate_sig: *mut f32, b: i32, t: i32, d: i32,
    );
    pub fn tm_smear_bwd(
        dx_out: *const Bf16, x_in: *const Bf16, w24: *const Bf16, lam_p: *const Bf16,
        gate_sig: *const f32, d_gate_pre: *mut f32,
        dx_in: *mut Bf16, d_w24: *mut f32, d_lam: *mut f32, b: i32, t: i32, d: i32,
    );
    pub fn tm_resid_x0_fwd(
        x_in: *const Bf16, x0: *const Bf16, x_out: *mut Bf16,
        rl_p: *const Bf16, xl_p: *const Bf16, n: i64,
    );
    pub fn tm_resid_x0_bwd(
        dx_inout: *mut Bf16, x_mixed: *const Bf16, x0: *const Bf16, dx0_acc: *mut f32,
        rl_p: *const Bf16, xl_p: *const Bf16, d_rl: *mut f32, d_xl: *mut f32, n: i64,
    );
    pub fn tm_resid_x0_skip_fwd(
        x_in: *const Bf16, x0: *const Bf16, x_skip: *const Bf16, x_out: *mut Bf16,
        rl_p: *const Bf16, xl_p: *const Bf16, sl_p: *const Bf16, n: i64,
    );
    pub fn tm_resid_x0_skip_bwd(
        dx_inout: *mut Bf16, x_mixed: *const Bf16, x0: *const Bf16, x_skip: *const Bf16,
        dx0_acc: *mut f32, dx_skip_out: *mut Bf16,
        rl_p: *const Bf16, xl_p: *const Bf16, sl_p: *const Bf16,
        d_rl: *mut f32, d_xl: *mut f32, d_sl: *mut f32, n: i64,
    );
    pub fn tm_backout_fwd(x_cur: *mut Bf16, x_bo: *const Bf16, bl_p: *const Bf16, n: i64);
    pub fn tm_backout_bwd(
        dx: *const Bf16, x_bo: *const Bf16, bl_p: *const Bf16,
        dx_bo: *mut Bf16, d_bl: *mut f32, n: i64,
    );
    pub fn tm_add_f32_to_bf16(dst: *mut Bf16, src: *const f32, n: i64);
    pub fn tm_ce_chunk_inplace(
        logits: *mut Bf16, bias: *const Bf16, targets: *const i32,
        dbias_acc: *mut f32, loss_sum: *mut f32, n_chunk: i32, v: i32, inv_scale: f32, softcap: f32, do_bwd: i32,
    );

    pub fn tm_quant_bf16_to_fp8(
        src_bf16: *const Bf16, dst_fp8_u8: *mut u8, scale3: *mut f32, n: i64,
    );
    pub fn tm_gemm_fp8_pure_w(
        w_trans: i32, m_pad: i32, n: i32, k: i32,
        a_fp8_u8: *const u8, a_scale_ptr: *const f32,
        w_fp8_u8: *const u8, w_scale_ptr: *const f32,
        c_bf16: *mut Bf16,
    ) -> i32;
    pub fn tm_gemm_fp8_dw_tn(
        m_out: i32, n_out: i32, k_pad: i32,
        a_fp8_u8: *const u8, a_scale_ptr: *const f32,
        b_fp8_u8: *const u8, b_scale_ptr: *const f32,
        c_bf16: *mut Bf16,
    ) -> i32;
    pub fn tm_transpose_fp8_experts(src_u8: *const u8, dst_u8: *mut u8, e: i32, rows: i32, cols: i32);
    pub fn tm_moe_fp8_fwd_group(
        e: i32, pad_offs_host: *const i32, n_out: i32, k_in: i32,
        x_fp8_u8: *const u8, x_scale_ptr: *const f32,
        w_fp8_u8: *const u8, w_scales: *const f32,
        y_bf16: *mut Bf16,
    ) -> i32;
    pub fn tm_moe_fp8_bwd_group(
        e: i32, pad_offs_host: *const i32, n_out: i32, k_in: i32,
        dy_fp8_u8: *const u8, dy_scale_ptr: *const f32,
        x_fp8_u8: *const u8, x_scale_ptr: *const f32,
        w_fp8_u8: *const u8, w_t_fp8_u8: *const u8, w_scales: *const f32,
        dx_bf16: *mut Bf16,
        m_q_all: *mut i8, m_s_all: *mut Bf16,
        beta_m: f32, is_first: i32, use_sr: i32, seed_base: u32,
    ) -> i32;

    pub fn tm_moe_route_fwd_pad(
        logits: *const f32, expert_bias: *const f32,
        topk_idx: *mut i32, topk_gates: *mut f32, raw_scores: *mut f32,
        meta_2e: *mut i32, cursors: *mut i32, step_counts: *mut f32,
        sorted_toks: *mut i32, sorted_slot: *mut i32, sorted_gates: *mut f32, tok_to_pos: *mut i32,
        n_tok: i32, e: i32, k: i32, align: i32, n_pad_cap: i32, record_step: i32,
    );
    pub fn tm_moe_gather_bf16_pad(src: *const Bf16, sorted_toks: *const i32, dst: *mut Bf16, n_rows: i32, d: i32);
    pub fn tm_moe_scatter_add_tok(
        y_exp: *const Bf16, tok_to_pos: *const i32, topk_gates: *const f32,
        out_bf16: *mut Bf16, n_tok: i32, k: i32, d: i32,
    );
    pub fn tm_moe_scatter_bwd_pad(
        drouted: *const Bf16, y_exp: *const Bf16,
        sorted_toks: *const i32, sorted_slot: *const i32, sorted_gates: *const f32,
        dy_exp: *mut Bf16, d_topk_gates: *mut f32, n_rows: i32, d: i32,
    );
    pub fn tm_moe_gather_bwd_tok(
        dx_exp: *const Bf16, tok_to_pos: *const i32,
        dx_bf16: *mut Bf16, n_tok: i32, k: i32, d: i32,
    );
    pub fn tm_moe_router_bwd(
        topk_idx: *const i32, raw_scores: *const f32, topk_gates: *const f32, d_topk_gates: *const f32,
        d_logits_bf16: *mut Bf16, n_tok: i32, e: i32, k: i32,
    );

    pub fn tm_nvfp4_sf_bytes(rows: i32, cols: i32) -> usize;
    pub fn tm_quant_fp8_to_nvfp4_experts(
        w_fp8_u8: *const u8,
        dst_w: *mut u8, dst_sf: *mut u8,
        dst_wt: *mut u8, dst_sft: *mut u8,
        e: i32, rows: i32, cols: i32,
    );
    pub fn tm_moe_nvfp4_fwd_group(
        e: i32, pad_offs_host: *const i32, n_out: i32, k_in: i32,
        x_bf16: *const Bf16,
        w_fp8_u8: *const u8,
        w_fp4_cache: *const u8, sf_w_cache: *const u8,
        w_scales: *const f32,
        y_bf16: *mut Bf16,
    ) -> i32;
    pub fn tm_moe_nvfp4_bwd_group(
        e: i32, pad_offs_host: *const i32, n_out: i32, k_in: i32,
        dy_bf16: *const Bf16, x_bf16: *const Bf16,
        w_fp8_u8: *const u8,
        wt_fp4_cache: *const u8, sf_wt_cache: *const u8,
        w_scales: *const f32,
        dx_bf16: *mut Bf16,
        m_q_all: *mut i8, m_s_all: *mut Bf16,
        beta_m: f32, is_first: i32, use_sr: i32, seed_base: u32,
    ) -> i32;
    pub fn tm_nvfp4_self_test() -> i32;

    pub fn tm_engram_gather_vram(
        row_ids: *const u32, table_w: *const Bf16, e_mem: *mut Bf16,
        n_tok: i32, n_heads: i32, d_head: i32,
    );
    pub fn tm_engram_scatter_slots_f32(
        slot_ids: *const u32, de_mem: *const Bf16, grad_slots: *mut f32,
        n_tok: i32, n_heads: i32, d_head: i32,
    );
    pub fn tm_engram_sparse_adam_vram(
        uniq_rows: *const u32, grad_slots: *const f32,
        table_w: *mut Bf16, table_m: *mut Bf16, table_v: *mut f32, table_step: *mut u32,
        n_uniq: i32, d_head: i32, lr: f32, beta1: f32, beta2: f32, eps: f32, seed: u32,
    );
    pub fn tm_engram_gate_fwd(
        h_in: *const Bf16, k_in: *const Bf16, v_in: *const Bf16,
        v_norm_out: *mut Bf16, alpha_out: *mut f32, inv_h_out: *mut f32,
        inv_k_out: *mut f32, inv_v_out: *mut f32, dot_out: *mut f32,
        n_tok: i32, d: i32,
    );
    pub fn tm_engram_conv_fwd(
        h_in: *const Bf16, v_in: *const Bf16, alpha: *const f32,
        v_norm: *const Bf16, w_conv: *const Bf16,
        c_out: *mut Bf16, h_out: *mut Bf16,
        b: i32, t: i32, d: i32, ksz: i32, dil: i32,
    );
    pub fn tm_engram_conv_bwd(
        dh_out: *const Bf16, c_out: *const Bf16, v_norm: *const Bf16, w_conv: *const Bf16,
        dv_norm_out: *mut Bf16, dw_conv_acc: *mut f32,
        b: i32, t: i32, d: i32, ksz: i32, dil: i32,
    );
    pub fn tm_engram_gate_bwd(
        dh_out: *const Bf16, dv_norm: *const Bf16,
        h_in: *const Bf16, k_in: *const Bf16, v_in: *const Bf16, v_norm: *const Bf16,
        alpha_buf: *const f32, inv_h_buf: *const f32, inv_k_buf: *const f32,
        inv_v_buf: *const f32, dot_buf: *const f32,
        dh_in_out: *mut Bf16, dk_out: *mut Bf16, dv_out: *mut Bf16,
        n_tok: i32, d: i32,
    );
    pub fn tm_engram_self_test() -> i32;
    pub fn tm_qkv_sconv_fwd(
        qkv: *mut Bf16, kv_raw: *mut Bf16,
        w_k: *const Bf16, w_v: *const Bf16,
        b: i32, t: i32, d: i32, kv_d: i32, ksz: i32,
    );
    pub fn tm_qkv_sconv_bwd(
        dqkv: *mut Bf16, kv_raw: *const Bf16,
        w_k: *const Bf16, w_v: *const Bf16,
        g_wk: *mut f32, g_wv: *mut f32, tmp_dkv: *mut Bf16,
        b: i32, t: i32, d: i32, kv_d: i32, ksz: i32,
    );
    pub fn tm_qkv_sconv_self_test() -> i32;
    pub fn tm_qkv_rope_qknorm_vresid_gqa_fwd(
        qkv: *const Bf16, q: *mut Bf16, k: *mut Bf16, v: *mut Bf16,
        v0_buf: *mut Bf16, v_lam_ptr: *const Bf16,
        h_n1: *const Bf16, v_gate_w: *const Bf16,
        q_inv_rms: *mut f32, k_inv_rms: *mut f32,
        b: i32, h: i32, h_kv: i32, t: i32, hd: i32, is_layer0: i32, use_qknorm: i32, use_vresid: i32, rope_base: f32,
    );
    pub fn tm_qkv_rope_qknorm_vresid_gqa_bwd(
        dq: *const Bf16, dk: *const Bf16, dv: *const Bf16,
        q_norm: *const Bf16, k_norm: *const Bf16,
        qkv_in: *const Bf16, v0_buf: *const Bf16, v_lam_ptr: *const Bf16,
        h_n1: *const Bf16, v_gate_w: *const Bf16,
        q_inv_rms: *const f32, k_inv_rms: *const f32,
        dqkv_out: *mut Bf16, dv0_acc: *mut f32, dv_lam_acc: *mut f32,
        dv_gate_acc: *mut f32, dh_n1_gate_acc: *mut f32,
        b: i32, h: i32, h_kv: i32, t: i32, hd: i32, is_layer0: i32, use_qknorm: i32, use_vresid: i32, rope_base: f32,
    );
    pub fn tm_flash_attn_gqa_swa_fwd(
        q: *const Bf16, k: *const Bf16, v: *const Bf16,
        o_btd: *mut Bf16, lse: *mut f32, b: i32, h: i32, h_kv: i32, t: i32, hd: i32, scale_mult: f32, window: i32,
    );
    pub fn tm_flash_attn_gqa_swa_bwd(
        q: *const Bf16, k: *const Bf16, v: *const Bf16,
        o_btd: *const Bf16, do_btd: *const Bf16, lse: *const f32, d_tmp: *mut f32,
        dq: *mut Bf16, dk: *mut Bf16, dv: *mut Bf16,
        b: i32, h: i32, h_kv: i32, t: i32, hd: i32, scale_mult: f32, window: i32,
    );
    pub fn tm_gqa_swa_self_test() -> i32;
    pub fn tm_attn_res_fwd(
        c_ptrs_host: *const *const Bf16,
        q: *const Bf16, h_out: *mut Bf16,
        w_out: *mut f32, inv_out: *mut f32,
        n_tok: i32, d: i32, m: i32,
    );
    pub fn tm_attn_res_bwd(
        dh_out: *const Bf16,
        c_ptrs_host: *const *const Bf16,
        q: *const Bf16, w_buf: *const f32, inv_buf: *const f32,
        dc_ptrs_host: *const *mut f32, dq_acc: *mut f32,
        n_tok: i32, d: i32, m: i32,
    );
    pub fn tm_attn_res_self_test() -> i32;
    pub fn tm_concat2_bf16(a: *const Bf16, b: *const Bf16, out: *mut Bf16, n_tok: i32, d: i32);
    pub fn tm_split_add_bf16(grad_in: *const Bf16, da_acc: *mut Bf16, db_out: *mut Bf16, n_tok: i32, d: i32);
}
