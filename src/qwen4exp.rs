// qwen4exp: llama.cpp's experimental Qwen4 architecture (its converter's example model is
// "Qwen/Qwen3.8-Flash-Next"). Ported from llama.cpp src/models/qwen4exp.cpp. Compared with Qwen3 MoE:
//   - hyper-connections (hc copies of the residual) replace every layer norm, the output norm too
//   - most layers are Gated DeltaNet linear attention (conv + recurrent state, no KV cache)
//   - full-attention layers have a sigmoid output gate and QSA sparse attention: each token attends to
//     the top-scoring blocks of compress_ratio tokens (a lightning indexer scores one pooled key per
//     block) plus the unfinished tail block
//   - MoE with a shared expert
//   - one linear layer adds an n-gram hash embedding (PLE) with a dilated causal conv
// CPU only. The recurrent state cannot be rolled back, so a prompt can reuse the cache only when it
// extends the tokens already in it.

use crate::batch::matmul;
use crate::gguf::{Gguf, KvVal, Tensor};
use crate::matvec::{axpy, dot_f32, matvec};
use crate::model::{moe_ffn, read_embedding, Experts, Ffn, FG_BATCH};
use crate::ops;
use crate::quant::*;
use rayon::prelude::*;

/// hyper-connection mixer: [n_embd, hc] norm, down, up, inject. A merged hc_*_down_inject tensor
/// (rows [down hc_lr | inject hc]) is the down matrix, with inject None
struct Mix {
    norm: Vec<f32>,
    down: usize,
    up: usize,
    inject: Option<usize>,
}

/// Gated DeltaNet layer
struct Lin {
    qkv: usize,        // attn_qkv, or attn_qkv_gate when z is None
    z: Option<usize>,  // attn_gate
    beta: usize,       // ssm_beta, or ssm_beta_alpha when alpha is None
    alpha: Option<usize>,
    conv: Vec<f32>, // [conv_dim][kconv]
    dt: Vec<f32>,
    a: Vec<f32>, // -exp(A_log)
    norm: Vec<f32>,
    out: usize,
}

/// QSA lightning indexer of a full-attention layer
struct Idx {
    q: usize,
    k: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct Full {
    q: usize, // per head [q hd | gate hd]
    k: usize,
    v: usize,
    o: usize,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx: Option<Idx>,
}

enum Kind {
    Lin(Lin),
    Full(Full),
}

struct QLayer {
    attn: Mix,
    ffn: Mix,
    kind: Kind,
    ex: Experts,
    sh: Ffn,
    sh_gate: Vec<f32>,
}

/// the n-gram hash embedding of the PLE layer
struct Ple {
    layer: usize,
    table: usize,
    scale: f32,
    dim: usize,
    n_heads: usize,
    ngram: usize,
    per_gram: usize,
    kconv: usize,
    eos: i64,
    mult: Vec<u64>,
    offs: Vec<u64>,
    voc: Vec<u64>,
    key: usize,
    value: usize,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>, // [hc_dim][kconv]
}

#[derive(Clone, Copy)]
struct Cfg {
    e: usize,
    hc: usize,
    hc_lr: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    n_rot: usize,
    sections: [usize; 4],
    rope_base: f64,
    attn_scale: f32,
    s: usize,
    hk: usize,
    hv: usize,
    kconv: usize,
    idx_h: usize,
    idx_d: usize,
    budget: usize,
    kpool: usize,
    n_used: usize,
    n_ctx: usize,
}

impl Cfg {
    fn hcd(&self) -> usize {
        self.hc * self.e
    }
    fn lo_w(&self) -> usize {
        self.hc_lr + self.hc
    }
    fn conv_dim(&self) -> usize {
        2 * self.s * self.hk + self.s * self.hv
    }
    fn vd(&self) -> usize {
        self.s * self.hv
    }
}

/// what one sequence leaves behind: per-layer recurrent states and caches
struct State {
    conv: Vec<Vec<f32>>,   // linear: per channel the last kconv-1 conv inputs, oldest first
    ssm: Vec<Vec<f32>>,    // linear: hv × S × S; row j of a head is column j of the reference state
    kc: Vec<Vec<f32>>,     // full: n_ctx × kv_dim
    vc: Vec<Vec<f32>>,     // full: n_ctx × kv_dim
    kraw: Vec<Vec<f32>>,   // QSA: n_ctx × idx_d raw indexer keys
    pooled: Vec<Vec<f32>>, // QSA: one normed, rotated key per finished block
    ple_hist: Vec<f32>,    // the last (kconv-1)·ngram normalized PLE vectors, oldest first
    toks: Vec<i32>,
    n: usize, // tokens in the state
}

/// scratch for one chunk of up to FG_BATCH tokens
#[derive(Default)]
struct Bufs {
    res: Vec<f32>,
    xn: Vec<f32>,
    lo: Vec<f32>,
    gate: Vec<f32>,
    mixed: Vec<f32>,
    out: Vec<f32>,
    qkvz: Vec<f32>,
    ba: Vec<f32>,
    bg: Vec<f32>,
    co: Vec<f32>,
    cot: Vec<f32>,
    o: Vec<f32>,
    otmp: Vec<f32>,
    qg: Vec<f32>,
    kb: Vec<f32>,
    vb: Vec<f32>,
    att: Vec<f32>,
    iq: Vec<f32>,
    ik: Vec<f32>,
    probs: Vec<f32>,
    moe_h: Vec<f32>,
    shg: Vec<f32>,
    shu: Vec<f32>,
    sho: Vec<f32>,
    emb: Vec<f32>,
    pkey: Vec<f32>,
    pval: Vec<f32>,
    cs: Vec<f32>,
    sn: Vec<f32>,
}

pub struct Qwen4Exp {
    c: Cfg,
    tok_embd: usize,
    output: usize,
    head: Mix,
    layers: Vec<QLayer>,
    ple: Option<Ple>,
    st: State,
    b: Bufs,
    pub summary: String,
}

fn key(s: &str) -> String {
    format!("qwen4exp.{s}")
}

fn u64s(g: &Gguf, k: &str) -> Option<Vec<u64>> {
    match g.kv(&key(k))? {
        KvVal::Num(v) => Some(vec![*v as u64]),
        _ => g.u64_arr(&key(k)),
    }
}

/// a per-layer value: an array, or one number for every layer
fn per_layer(g: &Gguf, k: &str, n: usize, def: u64) -> Vec<u64> {
    match g.kv(&key(k)) {
        Some(KvVal::Num(v)) => vec![*v as u64; n],
        Some(_) => {
            let mut a = g.u64_arr(&key(k)).unwrap_or_default();
            a.resize(n.max(a.len()), def);
            a
        }
        None => vec![def; n],
    }
}

impl Qwen4Exp {
    pub fn load(g: &Gguf, n_ctx: usize) -> Result<Qwen4Exp, String> {
        let num = |k: &str| g.num(&key(k), 0.0).max(0.0) as usize;
        let need = |k: &str| -> Result<usize, String> {
            match g.num(&key(k), 0.0) {
                v if v >= 1.0 => Ok(v as usize),
                _ => Err(format!("qwen4exp: {} is missing or zero", key(k))),
            }
        };
        let n_layer = need("block_count")?.saturating_sub(num("nextn_predict_layers"));
        let e = need("embedding_length")?;
        let n_head = need("attention.head_count")?;
        let n_head_kv = need("attention.head_count_kv")?;
        let hd = match num("attention.key_length") {
            0 => e / n_head,
            v => v,
        };
        if num("attention.value_length") != 0 && num("attention.value_length") != hd {
            return Err("qwen4exp: key_length and value_length differ".into());
        }
        let n_rot = match num("rope.dimension_count") {
            0 => hd,
            v => v.min(hd),
        };
        let sec = u64s(g, "rope.dimension_sections").ok_or("qwen4exp: rope.dimension_sections is missing")?;
        let mut sections = [0usize; 4];
        for (d, &v) in sections.iter_mut().zip(&sec) {
            *d = v as usize;
        }
        if sections.iter().sum::<usize>() == 0 {
            return Err("qwen4exp: rope.dimension_sections is empty".into());
        }
        if let Some(s) = g.str(&key("rope.scaling.type")) {
            if s != "none" {
                eprintln!("[warn] qwen4exp: rope scaling '{s}' is ignored");
            }
        }
        let c = Cfg {
            e,
            hc: need("hyper_connection.count")?,
            hc_lr: need("hyper_connection.low_rank")?,
            eps: g.num(&key("attention.layer_norm_rms_epsilon"), 1e-6) as f32,
            n_head,
            n_head_kv,
            hd,
            n_rot,
            sections,
            rope_base: g.num(&key("rope.freq_base"), 1e7),
            attn_scale: match g.num(&key("attention.scale"), 0.0) as f32 {
                0.0 => 1.0 / (hd as f32).sqrt(),
                v => v,
            },
            s: need("ssm.state_size")?,
            hk: need("ssm.group_count")?,
            hv: need("ssm.time_step_rank")?,
            kconv: need("ssm.conv_kernel")?,
            idx_h: num("attention.indexer.head_count"),
            idx_d: num("attention.indexer.key_length"),
            budget: num("attention.indexer.top_k"),
            kpool: 0,
            n_used: need("expert_used_count")?,
            n_ctx,
        };
        let mut c = c;
        if c.hc < 2 || c.hv % c.hk != 0 || n_head % n_head_kv != 0 || c.kconv < 2 {
            return Err(format!(
                "qwen4exp: bad config hc={} ssm heads {}/{} conv {} attn heads {n_head}/{n_head_kv}",
                c.hc, c.hv, c.hk, c.kconv
            ));
        }
        if num("ssm.inner_size") != 0 && num("ssm.inner_size") != c.vd() {
            return Err("qwen4exp: ssm.inner_size != state_size × time_step_rank".into());
        }
        let n_expert = need("expert_count")?;
        if c.n_used > n_expert {
            return Err("qwen4exp: expert_used_count > expert_count".into());
        }
        let ff_dense = num("feed_forward_length");
        let ff_exp = per_layer(g, "expert_feed_forward_length", n_layer, 0);
        let ff_sh = match num("expert_shared_feed_forward_length") {
            0 => ff_dense,
            v => v,
        };

        // which layers are linear: an explicit list, else every interval-th layer is full attention
        let recurrent: Vec<bool> = match g.u64_arr(&key("attention.recurrent_layers")) {
            Some(a) if a.len() >= n_layer => a[..n_layer].iter().map(|&v| v != 0).collect(),
            _ => {
                let iv = match num("full_attention_interval") {
                    0 => 4,
                    v => v,
                };
                (0..n_layer).map(|i| (i + 1) % iv != 0).collect()
            }
        };
        let ratios = per_layer(g, "attention.compress_ratios", n_layer, 0);
        for i in 0..n_layer {
            let r = ratios[i] as usize;
            if r == 0 || recurrent[i] {
                continue;
            }
            if c.kpool != 0 && r != c.kpool {
                return Err("qwen4exp: QSA layers must share one compress ratio".into());
            }
            c.kpool = r;
        }
        if c.kpool > 0 && (c.kpool == 1 || c.budget == 0 || c.budget % c.kpool != 0 || c.idx_h == 0 || c.idx_d == 0) {
            return Err(format!("qwen4exp: bad QSA config ratio={} budget={} heads={}", c.kpool, c.budget, c.idx_h));
        }

        let t = |name: &str| g.tensor_index(name).ok_or_else(|| format!("qwen4exp: tensor {name} is missing"));
        let opt = |name: &str| g.tensor_index(name);
        let vecf = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let v = g.load_f32(name).ok_or_else(|| format!("qwen4exp: tensor {name} is missing or of an unsupported type"))?;
            if v.len() != len {
                return Err(format!("qwen4exp: {name} has {} values, expected {len}", v.len()));
            }
            Ok(v)
        };
        let shape = |id: usize, cols: usize, rows: usize| -> Result<usize, String> {
            let x = &g.tensors[id];
            if x.cols() != cols || x.rows() != rows {
                return Err(format!("qwen4exp: {} is {}x{}, expected {cols}x{rows}", x.name, x.cols(), x.rows()));
            }
            Ok(id)
        };
        let hcd = c.hcd();
        let mix = |pre: &str, inject: bool| -> Result<Mix, String> {
            let norm = vecf(&format!("{pre}_norm.weight"), hcd)?;
            let up = shape(t(&format!("{pre}_up.weight"))?, c.hc_lr, hcd)?;
            if let Some(di) = opt(&format!("{pre}_down_inject.weight")) {
                return Ok(Mix { norm, down: shape(di, hcd, c.lo_w())?, up, inject: None });
            }
            let down = shape(t(&format!("{pre}_down.weight"))?, hcd, c.hc_lr)?;
            let inject = if inject { Some(shape(t(&format!("{pre}_inject.weight"))?, hcd, c.hc)?) } else { None };
            Ok(Mix { norm, down, up, inject })
        };

        let tok_embd = t("token_embd.weight")?;
        let n_vocab = g.tensors[tok_embd].rows();
        let output = opt("output.weight").unwrap_or(tok_embd);
        shape(output, e, n_vocab)?;
        let head = mix("output_hc", false)?;

        let mut layers = Vec::with_capacity(n_layer);
        let (s, hk, hv, cd, vd) = (c.s, c.hk, c.hv, c.conv_dim(), c.vd());
        for il in 0..n_layer {
            let b = |n: &str| format!("blk.{il}.{n}");
            let kind = if recurrent[il] {
                let (qkv, z) = match opt(&b("attn_qkv_gate.weight")) {
                    Some(m) => (shape(m, e, cd + vd)?, None),
                    None => (shape(t(&b("attn_qkv.weight"))?, e, cd)?, Some(shape(t(&b("attn_gate.weight"))?, e, vd)?)),
                };
                let (beta, alpha) = match opt(&b("ssm_beta_alpha.weight")) {
                    Some(m) => (shape(m, e, 2 * hv)?, None),
                    None => (shape(t(&b("ssm_beta.weight"))?, e, hv)?, Some(shape(t(&b("ssm_alpha.weight"))?, e, hv)?)),
                };
                Kind::Lin(Lin {
                    qkv,
                    z,
                    beta,
                    alpha,
                    conv: vecf(&b("ssm_conv1d.weight"), cd * c.kconv)?,
                    dt: vecf(&b("ssm_dt.bias"), hv)?,
                    a: vecf(&b("ssm_a"), hv)?,
                    norm: vecf(&b("ssm_norm.weight"), s)?,
                    out: shape(t(&b("ssm_out.weight"))?, vd, e)?,
                })
            } else {
                let idx = if ratios[il] > 0 {
                    Some(Idx {
                        q: shape(t(&b("indexer.q_proj.weight"))?, e, c.idx_h * c.idx_d)?,
                        k: shape(t(&b("indexer.k_proj.weight"))?, e, c.idx_d)?,
                        q_norm: vecf(&b("indexer.q_norm.weight"), c.idx_d)?,
                        k_norm: vecf(&b("indexer.k_norm.weight"), c.idx_d)?,
                    })
                } else {
                    None
                };
                Kind::Full(Full {
                    q: shape(t(&b("attn_q.weight"))?, e, 2 * n_head * hd)?,
                    k: shape(t(&b("attn_k.weight"))?, e, n_head_kv * hd)?,
                    v: shape(t(&b("attn_v.weight"))?, e, n_head_kv * hd)?,
                    o: shape(t(&b("attn_output.weight"))?, n_head * hd, e)?,
                    q_norm: vecf(&b("attn_q_norm.weight"), hd)?,
                    k_norm: vecf(&b("attn_k_norm.weight"), hd)?,
                    idx,
                })
            };
            let gate_inp = shape(t(&b("ffn_gate_inp.weight"))?, e, n_expert)?;
            let down = t(&b("ffn_down_exps.weight"))?;
            let ff = match ff_exp[il] as usize {
                0 => g.tensors[down].cols(),
                v => v,
            };
            shape(down, ff, e * n_expert)?;
            let ex = match opt(&b("ffn_gate_up_exps.weight")) {
                Some(m) => {
                    shape(m, e, 2 * ff * n_expert)?;
                    Experts { gate_inp, gate: m, up: m, down, ff, merged: true, norm_w: true }
                }
                None => {
                    let gate = shape(t(&b("ffn_gate_exps.weight"))?, e, ff * n_expert)?;
                    let up = shape(t(&b("ffn_up_exps.weight"))?, e, ff * n_expert)?;
                    Experts { gate_inp, gate, up, down, ff, merged: false, norm_w: true }
                }
            };
            let sh_ff = g.tensors[t(&b("ffn_gate_shexp.weight"))?].rows();
            if ff_sh != 0 && sh_ff != ff_sh {
                return Err(format!("qwen4exp: layer {il} shared expert ff {sh_ff} != {ff_sh}"));
            }
            let sh = Ffn {
                gate: shape(t(&b("ffn_gate_shexp.weight"))?, e, sh_ff)?,
                up: shape(t(&b("ffn_up_shexp.weight"))?, e, sh_ff)?,
                down: shape(t(&b("ffn_down_shexp.weight"))?, sh_ff, e)?,
                ff: sh_ff,
            };
            layers.push(QLayer {
                attn: mix(&b("hc_attn"), true)?,
                ffn: mix(&b("hc_ffn"), true)?,
                kind,
                ex,
                sh,
                sh_gate: vecf(&b("ffn_gate_inp_shexp.weight"), e)?,
            });
        }

        // PLE: one linear layer, hashed rows of a shared table
        let ple = match u64s(g, "ple.layers") {
            None => None,
            Some(pl) if pl.is_empty() => None,
            Some(pl) => {
                if pl.len() != 1 || pl[0] as usize >= n_layer || !recurrent[pl[0] as usize] {
                    return Err("qwen4exp: PLE needs exactly one linear-attention layer".into());
                }
                let layer = pl[0] as usize;
                let ngram = need("ple.ngram_size")?;
                let per_gram = need("ple.heads_per_ngram")?;
                let n_heads = (ngram.max(2) - 1) * per_gram;
                let dim = need("embedding_length_per_layer_input")?;
                if ngram < 2 || n_heads * dim != e {
                    return Err(format!("qwen4exp: PLE n-gram {ngram} × {per_gram} heads × {dim} != n_embd {e}"));
                }
                let mult = u64s(g, "ple.layer_multipliers").unwrap_or_default();
                let offs = u64s(g, "ple.head_offsets").unwrap_or_default();
                let voc = u64s(g, "ple.head_vocab_sizes").unwrap_or_default();
                if mult.len() < ngram || offs.len() < n_heads || voc.len() < n_heads || voc[..n_heads].contains(&0) {
                    return Err("qwen4exp: PLE hash constants are missing".into());
                }
                let table = t("per_layer_token_embd.weight").map_err(|_| {
                    "qwen4exp: per_layer_token_embd.weight is missing (a file converted with --no-ple keeps it in a separate GGUF, which fastgguf cannot load)".to_string()
                })?;
                let rows = g.tensors[table].rows() as u64;
                if g.tensors[table].cols() != dim || (0..n_heads).any(|h| offs[h] + voc[h] > rows) {
                    return Err("qwen4exp: per_layer_token_embd does not fit the PLE head ranges".into());
                }
                let scale = match opt("per_layer_token_embd.scale") {
                    Some(_) => vecf("per_layer_token_embd.scale", 1)?[0],
                    None => 1.0,
                };
                let b = |n: &str| format!("blk.{layer}.{n}");
                let kconv = need("ple.conv_kernel")?;
                Some(Ple {
                    layer,
                    table,
                    scale,
                    dim,
                    n_heads,
                    ngram,
                    per_gram,
                    kconv,
                    eos: g.num(&key("ple.eos_token_id"), 0.0) as i64,
                    mult,
                    offs,
                    voc,
                    key: shape(t(&b("ple_key.weight"))?, e, hcd)?,
                    value: shape(t(&b("ple_value.weight"))?, e, e)?,
                    norm_key: vecf(&b("ple_norm_key.weight"), hcd)?,
                    norm_query: vecf(&b("ple_norm_query.weight"), hcd)?,
                    norm_conv: vecf(&b("ple_norm_conv.weight"), hcd)?,
                    conv: vecf(&b("ple_conv1d.weight"), hcd * kconv)?,
                })
            }
        };

        // state
        let mut st = State {
            conv: Vec::new(),
            ssm: Vec::new(),
            kc: Vec::new(),
            vc: Vec::new(),
            kraw: Vec::new(),
            pooled: Vec::new(),
            ple_hist: vec![0.0; ple.as_ref().map_or(0, |p| (p.kconv - 1) * p.ngram * hcd)],
            toks: Vec::with_capacity(n_ctx),
            n: 0,
        };
        let kvd = n_head_kv * hd;
        let mut bytes = 0usize;
        for l in &layers {
            let (mut conv, mut ssm, mut kc, mut vc, mut kraw, mut pooled) = (0, 0, 0, 0, 0, 0);
            match &l.kind {
                Kind::Lin(_) => (conv, ssm) = ((c.kconv - 1) * cd, hv * s * s),
                Kind::Full(f) => {
                    (kc, vc) = (n_ctx * kvd, n_ctx * kvd);
                    if f.idx.is_some() {
                        (kraw, pooled) = (n_ctx * c.idx_d, (n_ctx / c.kpool + 1) * c.idx_d);
                    }
                }
            }
            bytes += 4 * (conv + ssm + kc + vc + kraw + pooled);
            st.conv.push(vec![0.0; conv]);
            st.ssm.push(vec![0.0; ssm]);
            st.kc.push(vec![0.0; kc]);
            st.vc.push(vec![0.0; vc]);
            st.kraw.push(vec![0.0; kraw]);
            st.pooled.push(vec![0.0; pooled]);
        }

        let n = FG_BATCH;
        let max_ff = layers.iter().map(|l| l.ex.ff).max().unwrap_or(0);
        let max_sh = layers.iter().map(|l| l.sh.ff).max().unwrap_or(0);
        let b = Bufs {
            res: vec![0.0; n * hcd],
            xn: vec![0.0; n * hcd],
            lo: vec![0.0; n * c.lo_w()],
            gate: vec![0.0; n * hcd],
            mixed: vec![0.0; n * e],
            out: vec![0.0; n * e],
            qkvz: vec![0.0; n * (cd + vd)],
            ba: vec![0.0; n * 2 * hv],
            bg: vec![0.0; n * 2 * hv],
            co: vec![0.0; n * cd],
            cot: vec![0.0; n * cd],
            o: vec![0.0; n * vd],
            otmp: vec![0.0; n * vd],
            qg: vec![0.0; n * 2 * n_head * hd],
            kb: vec![0.0; n * kvd],
            vb: vec![0.0; n * kvd],
            att: vec![0.0; n * n_head * hd],
            iq: vec![0.0; n * c.idx_h * c.idx_d],
            ik: vec![0.0; n * c.idx_d],
            probs: vec![0.0; n_expert],
            moe_h: vec![0.0; c.n_used * max_ff],
            shg: vec![0.0; n * max_sh],
            shu: vec![0.0; n * max_sh],
            sho: vec![0.0; n * e],
            emb: vec![0.0; n * e],
            pkey: vec![0.0; n * hcd],
            pval: vec![0.0; n * e],
            cs: vec![0.0; c.n_rot / 2 + 1],
            sn: vec![0.0; c.n_rot / 2 + 1],
        };

        let n_lin = recurrent.iter().filter(|&&r| r).count();
        let n_qsa = layers.iter().filter(|l| matches!(&l.kind, Kind::Full(f) if f.idx.is_some())).count();
        let summary = format!(
            "[qwen4exp] layers={n_layer} (linear={n_lin}, full={}, qsa={n_qsa}), embd={e}, hc={}x{}, heads={n_head}/{n_head_kv}x{hd} rot={n_rot}, \
             delta-net {hk}/{hv}x{s}, experts {}/{n_expert} ff={max_ff} + shared ff={max_sh}{}{}, ctx={n_ctx}, state={:.0}MB",
            n_layer - n_lin,
            c.hc,
            c.hc_lr,
            c.n_used,
            if c.kpool > 0 { format!(", qsa block={} budget={} idx={}x{}", c.kpool, c.budget, c.idx_h, c.idx_d) } else { String::new() },
            match &ple {
                Some(p) => format!(", ple layer={} ngram={} heads={} table={}", p.layer, p.ngram, p.n_heads, type_name(g.tensors[p.table].typ)),
                None => String::new(),
            },
            bytes as f64 / 1048576.0
        );
        Ok(Qwen4Exp { c, tok_embd, output, head, layers, ple, st, b, summary })
    }

    pub fn n_vocab(&self, g: &Gguf) -> usize {
        g.tensors[self.output].rows()
    }

    pub fn n_embd(&self) -> usize {
        self.c.e
    }

    /// the 2D weight matrices that go through matvec (for the repack step)
    pub fn matrices(&self) -> Vec<usize> {
        let mut v = vec![self.output, self.head.down, self.head.up];
        for l in &self.layers {
            for m in [&l.attn, &l.ffn] {
                v.extend([m.down, m.up]);
                v.extend(m.inject);
            }
            match &l.kind {
                Kind::Lin(x) => {
                    v.extend([x.qkv, x.beta, x.out]);
                    v.extend(x.z);
                    v.extend(x.alpha);
                }
                Kind::Full(x) => {
                    v.extend([x.q, x.k, x.v, x.o]);
                    if let Some(i) = &x.idx {
                        v.extend([i.q, i.k]);
                    }
                }
            }
            v.extend([l.sh.gate, l.sh.up, l.sh.down]);
        }
        if let Some(p) = &self.ple {
            v.extend([p.key, p.value]);
        }
        v
    }

    /// tokens at positions pos0.. (pos0 = 0 starts a new sequence, otherwise it must continue the
    /// one in the state); logits of the last token if want_logits
    pub fn forward(&mut self, t: &[Tensor], toks: &[i32], pos0: usize, logits: &mut [f32], want_logits: bool) -> Result<(), String> {
        if pos0 != self.st.n && pos0 != 0 {
            return Err(format!("qwen4exp: position {pos0} does not continue the {} tokens in the recurrent state", self.st.n));
        }
        if pos0 + toks.len() > self.c.n_ctx {
            return Err(format!("context full ({} tokens)", self.c.n_ctx));
        }
        if pos0 == 0 {
            self.reset();
        }
        let nchunks = toks.len().div_ceil(FG_BATCH);
        for (ci, ch) in toks.chunks(FG_BATCH).enumerate() {
            let p = pos0 + ci * FG_BATCH;
            self.st.toks.truncate(p);
            self.st.toks.extend_from_slice(ch);
            let r = self.chunk(t, ch, p, logits, want_logits && ci + 1 == nchunks);
            if r.is_err() {
                // the state is half-updated: the next request starts from scratch
                self.st.n = usize::MAX;
                return r;
            }
            self.st.n = p + ch.len();
        }
        Ok(())
    }

    /// how many tokens of ids the state can keep: all of them if ids extends what it holds, else 0
    pub fn reusable_prefix(&self, seq: &[i32], ids: &[i32]) -> usize {
        let n = seq.len();
        if n > 0 && n == self.st.n && n < ids.len() && ids[..n] == *seq {
            n
        } else {
            0
        }
    }

    fn reset(&mut self) {
        let st = &mut self.st;
        for v in st.conv.iter_mut().chain(st.ssm.iter_mut()) {
            v.fill(0.0);
        }
        st.ple_hist.fill(0.0);
        st.n = 0;
    }

    fn chunk(&mut self, t: &[Tensor], toks: &[i32], pos0: usize, logits: &mut [f32], want_logits: bool) -> Result<(), String> {
        let Qwen4Exp { c, tok_embd, output, head, layers, ple, st, b, .. } = self;
        let (c, nb, e, hcd) = (*c, toks.len(), c.e, c.hcd());
        for (r, &tok) in toks.iter().enumerate() {
            read_embedding(&t[*tok_embd], tok, &mut b.mixed[r * e..(r + 1) * e], 1.0)?;
            for s in 0..c.hc {
                b.res[r * hcd + s * e..r * hcd + (s + 1) * e].copy_from_slice(&b.mixed[r * e..(r + 1) * e]);
            }
        }
        for (il, l) in layers.iter().enumerate() {
            if let Some(p) = ple.as_ref().filter(|p| p.layer == il) {
                ple_layer(t, &c, p, st, b, nb, pos0)?;
            }
            hc_mix(t, &c, &l.attn, b, 0, nb)?;
            match &l.kind {
                Kind::Lin(x) => linear(t, &c, x, &mut st.conv[il], &mut st.ssm[il], b, nb)?,
                Kind::Full(x) => full(t, &c, x, il, st, b, nb, pos0)?,
            }
            hc_combine(&c, b, nb);
            hc_mix(t, &c, &l.ffn, b, 0, nb)?;
            for r in 0..nb {
                let x = &b.mixed[r * e..(r + 1) * e];
                moe_ffn(t, l.ex, e, c.n_used, x, &mut b.out[r * e..(r + 1) * e], &mut b.probs, &mut b.moe_h)?;
            }
            let lf = l.sh.ff;
            l.sh.run_batch(t, false, &b.mixed, e, &mut b.shg, &mut b.shu, lf, &mut b.sho, nb)?;
            let (mixed, sho) = (&b.mixed, &b.sho);
            rows_mut(&mut b.out[..nb * e], e, |r, o| {
                let w = ops::sigmoid(dot_f32(&l.sh_gate, &mixed[r * e..(r + 1) * e]));
                axpy(o, w, &sho[r * e..(r + 1) * e]);
            });
            hc_combine(&c, b, nb);
        }
        if want_logits {
            // the final mixer is the output norm
            hc_mix(t, &c, head, b, nb - 1, 1)?;
            matvec(&t[*output], &b.mixed[(nb - 1) * e..nb * e], logits)?;
        }
        Ok(())
    }
}

/// f on each w-wide row of buf: in parallel, or in order when the work is too small to share
fn rows_mut<F: Fn(usize, &mut [f32]) + Sync + Send>(buf: &mut [f32], w: usize, f: F) {
    if buf.len() < 1 << 14 {
        buf.chunks_mut(w).enumerate().for_each(|(r, x)| f(r, x));
    } else {
        buf.par_chunks_mut(w).enumerate().for_each(|(r, x)| f(r, x));
    }
}

/// grouped RMSNorm of the hc streams, the low-rank gate, and the gated mean of the streams
/// (build_hc_mix): rows b0..b0+nb of b.res → b.mixed, the inject weights → b.lo[hc_lr..]
fn hc_mix(t: &[Tensor], c: &Cfg, m: &Mix, b: &mut Bufs, b0: usize, nb: usize) -> Result<(), String> {
    let (e, hc, hcd, w) = (c.e, c.hc, c.hcd(), c.lo_w());
    let (res, norm) = (&b.res, &m.norm);
    rows_mut(&mut b.xn[b0 * hcd..(b0 + nb) * hcd], hcd, |r, xn| {
        xn.copy_from_slice(&res[(b0 + r) * hcd..(b0 + r + 1) * hcd]);
        for s in 0..hc {
            ops::rmsnorm_w(&mut xn[s * e..(s + 1) * e], &norm[s * e..(s + 1) * e], c.eps);
        }
    });
    let xn = &b.xn[b0 * hcd..(b0 + nb) * hcd];
    let lo = &mut b.lo[b0 * w..(b0 + nb) * w];
    matmul(&t[m.down], xn, hcd, lo, w, nb)?;
    if let Some(inj) = m.inject {
        matmul(&t[inj], xn, hcd, &mut lo[c.hc_lr..], w, nb)?;
    }
    let inv = 1.0 / hc as f32;
    for r in 0..nb {
        let row = &mut lo[r * w..(r + 1) * w];
        row.iter_mut().for_each(|v| *v *= inv);
        row[..c.hc_lr].iter_mut().for_each(|v| *v = ops::silu(*v));
    }
    matmul(&t[m.up], lo, w, &mut b.gate[b0 * hcd..(b0 + nb) * hcd], hcd, nb)?;
    let gate = &b.gate;
    rows_mut(&mut b.mixed[b0 * e..(b0 + nb) * e], e, |r, mx| {
        let (xn, g) = (&xn[r * hcd..(r + 1) * hcd], &gate[(b0 + r) * hcd..(b0 + r + 1) * hcd]);
        for (i, v) in mx.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for s in 0..hc {
                sum += xn[s * e + i] * ops::sigmoid(g[s * e + i]);
            }
            *v = sum * inv;
        }
    });
    Ok(())
}

/// residual stream s += 2·sigmoid(inject_s) · block output (build_hc_combine)
fn hc_combine(c: &Cfg, b: &mut Bufs, nb: usize) {
    let (e, hc, hcd, w) = (c.e, c.hc, c.hcd(), c.lo_w());
    let (lo, out) = (&b.lo, &b.out);
    rows_mut(&mut b.res[..nb * hcd], hcd, |r, res| {
        let o = &out[r * e..(r + 1) * e];
        for s in 0..hc {
            let wt = ops::sigmoid(lo[r * w + c.hc_lr + s]) * 2.0;
            res[s * e..(s + 1) * e].iter_mut().zip(o).for_each(|(x, &v)| *x += v * wt);
        }
    });
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// x / sqrt(Σx² + eps), as llama.cpp's build_gdn_l2_norm
fn l2norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f64;
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let s1 = 1.0 / ((ss / n) as f32 + eps / n as f32).sqrt();
    let s2 = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v = *v * s1 * s2);
}

/// Gated DeltaNet over nb tokens: b.mixed → b.out
fn linear(t: &[Tensor], c: &Cfg, l: &Lin, hist: &mut [f32], ssm: &mut [f32], b: &mut Bufs, nb: usize) -> Result<(), String> {
    let (e, s, hk, hv, k) = (c.e, c.s, c.hk, c.hv, c.kconv);
    let (cd, vd) = (c.conv_dim(), c.vd());
    let wq = cd + vd;
    let x = &b.mixed[..nb * e];
    matmul(&t[l.qkv], x, e, &mut b.qkvz, wq, nb)?;
    if let Some(z) = l.z {
        matmul(&t[z], x, e, &mut b.qkvz[cd..], wq, nb)?;
    }
    matmul(&t[l.beta], x, e, &mut b.ba, 2 * hv, nb)?;
    if let Some(a) = l.alpha {
        matmul(&t[a], x, e, &mut b.ba[hv..], 2 * hv, nb)?;
    }
    for r in 0..nb {
        let (ba, bg) = (&b.ba[r * 2 * hv..(r + 1) * 2 * hv], &mut b.bg[r * 2 * hv..(r + 1) * 2 * hv]);
        for h in 0..hv {
            bg[h] = ops::sigmoid(ba[h]);
            bg[hv + h] = (softplus(ba[hv + h] + l.dt[h]) * l.a[h]).exp();
        }
    }
    // causal depthwise conv over the last k inputs, then SiLU (ggml_ssm_conv): channels in
    // parallel, the tokens of the chunk in order inside each channel
    let (xin, km) = (&b.qkvz, k - 1);
    let cot = &mut b.cot[..cd * nb];
    cot.par_chunks_mut(nb * 64).zip(hist.par_chunks_mut(km * 64)).enumerate().for_each(|(blk, (ob, hb))| {
        for (i, (o, h)) in ob.chunks_mut(nb).zip(hb.chunks_mut(km)).enumerate() {
            let ch = blk * 64 + i;
            let w = &l.conv[ch * k..(ch + 1) * k];
            for (r, ov) in o.iter_mut().enumerate() {
                let x = xin[r * wq + ch];
                let mut sum = 0.0f32;
                for kk in 0..km {
                    sum += h[kk] * w[kk];
                }
                sum += x * w[km];
                *ov = ops::silu(sum);
                h.copy_within(1.., 0);
                h[km - 1] = x;
            }
        }
    });
    let cot = &*cot;
    rows_mut(&mut b.co[..nb * cd], cd, |r, co| {
        for (ch, v) in co.iter_mut().enumerate() {
            *v = cot[ch * nb + r];
        }
        for h in 0..2 * hk {
            l2norm(&mut co[h * s..(h + 1) * s], c.eps);
        }
    });
    // the delta rule per value head; heads are independent
    let (co, bg) = (&b.co, &b.bg);
    let scale = 1.0 / (s as f32).sqrt();
    ssm.par_chunks_mut(s * s).zip(b.otmp.par_chunks_mut(nb * s)).enumerate().for_each(|(h, (m, ot))| {
        let kh = h % hk;
        for r in 0..nb {
            let row = &co[r * cd..(r + 1) * cd];
            let (q, kv, v) = (&row[kh * s..(kh + 1) * s], &row[(hk + kh) * s..(hk + kh + 1) * s], &row[(2 * hk + h) * s..(2 * hk + h + 1) * s]);
            let (beta, eg) = (bg[r * 2 * hv + h], bg[r * 2 * hv + hv + h]);
            m.iter_mut().for_each(|x| *x *= eg);
            for j in 0..s {
                let mr = &mut m[j * s..(j + 1) * s];
                let d = (v[j] - dot_f32(mr, kv)) * beta;
                axpy(mr, d, kv);
            }
            let o = &mut ot[r * s..(r + 1) * s];
            for (j, ov) in o.iter_mut().enumerate() {
                *ov = dot_f32(&m[j * s..(j + 1) * s], q) * scale;
            }
        }
    });
    // per-head RMSNorm × weight × sigmoid(z), then the output projection
    for r in 0..nb {
        for h in 0..hv {
            let o = &mut b.o[r * vd + h * s..r * vd + (h + 1) * s];
            o.copy_from_slice(&b.otmp[h * nb * s + r * s..h * nb * s + (r + 1) * s]);
            ops::rmsnorm_w(o, &l.norm, c.eps);
            let z = &b.qkvz[r * wq + cd + h * s..r * wq + cd + (h + 1) * s];
            o.iter_mut().zip(z).for_each(|(v, &zv)| *v *= ops::sigmoid(zv));
        }
    }
    matmul(&t[l.out], &b.o, vd, &mut b.out, e, nb)
}

/// interleaved M-RoPE angles (ggml IMROPE, neox pairs) for the four position components
fn rope_angles(c: &Cfg, pos: [usize; 4], cs: &mut [f32], sn: &mut [f32]) {
    let half = c.n_rot / 2;
    let sect: usize = c.sections.iter().sum();
    let sc = &c.sections;
    for i in 0..half {
        let sector = i % sect;
        let p = if sector % 3 == 1 && sector < 3 * sc[1] {
            pos[1]
        } else if sector % 3 == 2 && sector < 3 * sc[2] {
            pos[2]
        } else if sector % 3 == 0 && sector < 3 * sc[0] {
            pos[0]
        } else {
            pos[3]
        };
        let th = p as f64 / c.rope_base.powf((2 * i) as f64 / c.n_rot as f64);
        cs[i] = th.cos() as f32;
        sn[i] = th.sin() as f32;
    }
}

fn rope_apply(x: &mut [f32], half: usize, cs: &[f32], sn: &[f32]) {
    for i in 0..half {
        let (a, bb) = (x[i], x[i + half]);
        x[i] = a * cs[i] - bb * sn[i];
        x[i + half] = a * sn[i] + bb * cs[i];
    }
}

/// libstdc++ std::partial_sort's selection (__heap_select with comp = greater), which ggml_top_k
/// runs: the same set of indices llama.cpp keeps, ties included
fn top_k_like_ggml(score: &[f32], k: usize) -> Vec<usize> {
    let cmp = |a: usize, b: usize| score[a] > score[b];
    let mut v: Vec<usize> = (0..score.len()).collect();
    fn adjust(v: &mut [usize], mut hole: usize, len: usize, val: usize, cmp: &dyn Fn(usize, usize) -> bool) {
        let top = hole;
        let mut child = hole;
        while child < (len - 1) / 2 {
            child = 2 * (child + 1);
            if cmp(v[child], v[child - 1]) {
                child -= 1;
            }
            v[hole] = v[child];
            hole = child;
        }
        if len & 1 == 0 && child == (len - 2) / 2 {
            child = 2 * (child + 1);
            v[hole] = v[child - 1];
            hole = child - 1;
        }
        // __push_heap
        let mut parent = hole.wrapping_sub(1) / 2;
        while hole > top && cmp(v[parent], val) {
            v[hole] = v[parent];
            hole = parent;
            parent = hole.wrapping_sub(1) / 2;
        }
        v[hole] = val;
    }
    if k >= 2 {
        let mut parent = (k - 2) / 2;
        loop {
            let val = v[parent];
            adjust(&mut v, parent, k, val, &cmp);
            if parent == 0 {
                break;
            }
            parent -= 1;
        }
    }
    for i in k..v.len() {
        if cmp(v[i], v[0]) {
            let val = v[i];
            v[i] = v[0];
            adjust(&mut v, 0, k, val, &cmp);
        }
    }
    v.truncate(k);
    v
}

/// gated full attention over nb tokens (QSA when the layer has an indexer): b.mixed → b.out
#[allow(clippy::too_many_arguments)]
fn full(t: &[Tensor], c: &Cfg, l: &Full, il: usize, st: &mut State, b: &mut Bufs, nb: usize, pos0: usize) -> Result<(), String> {
    let (e, nh, nkv, hd) = (c.e, c.n_head, c.n_head_kv, c.hd);
    let (qw, kvd, half) = (2 * nh * hd, nkv * hd, c.n_rot / 2);
    let x = &b.mixed[..nb * e];
    matmul(&t[l.q], x, e, &mut b.qg, qw, nb)?;
    matmul(&t[l.k], x, e, &mut b.kb, kvd, nb)?;
    matmul(&t[l.v], x, e, &mut b.vb, kvd, nb)?;
    let (ihd, id) = (c.idx_h * c.idx_d, c.idx_d);
    if let Some(ix) = &l.idx {
        matmul(&t[ix.q], x, e, &mut b.iq, ihd, nb)?;
        matmul(&t[ix.k], x, e, &mut b.ik, id, nb)?;
    }
    let (kc, vc) = (&mut st.kc[il], &mut st.vc[il]);
    let mut keep: Vec<usize> = Vec::new();
    for r in 0..nb {
        let pos = pos0 + r;
        rope_angles(c, [pos, pos, pos, 0], &mut b.cs, &mut b.sn);
        let qr = &mut b.qg[r * qw..(r + 1) * qw];
        for h in 0..nh {
            let q = &mut qr[h * 2 * hd..h * 2 * hd + hd];
            ops::rmsnorm_w(q, &l.q_norm, c.eps);
            rope_apply(q, half, &b.cs, &b.sn);
        }
        let kr = &mut b.kb[r * kvd..(r + 1) * kvd];
        for h in 0..nkv {
            let k = &mut kr[h * hd..(h + 1) * hd];
            ops::rmsnorm_w(k, &l.k_norm, c.eps);
            rope_apply(k, half, &b.cs, &b.sn);
        }
        kc[pos * kvd..(pos + 1) * kvd].copy_from_slice(kr);
        vc[pos * kvd..(pos + 1) * kvd].copy_from_slice(&b.vb[r * kvd..(r + 1) * kvd]);

        // QSA: the cells this token attends to
        let sparse = match &l.idx {
            None => false,
            Some(ix) => {
                let kp = c.kpool;
                let (kraw, pooled) = (&mut st.kraw[il], &mut st.pooled[il]);
                kraw[pos * id..(pos + 1) * id].copy_from_slice(&b.ik[r * id..(r + 1) * id]);
                if (pos + 1) % kp == 0 {
                    // a finished block: mean of its raw keys, normed, rotated to its first member
                    let j = pos / kp;
                    let pk = &mut pooled[j * id..(j + 1) * id];
                    pk.copy_from_slice(&kraw[j * kp * id..(j * kp + 1) * id]);
                    for m in 1..kp {
                        let src = &kraw[(j * kp + m) * id..(j * kp + m + 1) * id];
                        pk.iter_mut().zip(src).for_each(|(a, &v)| *a += v);
                    }
                    pk.iter_mut().for_each(|v| *v *= 1.0 / kp as f32);
                    ops::rmsnorm_w(pk, &ix.k_norm, c.eps);
                    let p0 = j * kp;
                    let (mut cs, mut sn) = (vec![0.0f32; half + 1], vec![0.0f32; half + 1]);
                    rope_angles(c, [p0, p0, p0, p0], &mut cs, &mut sn);
                    rope_apply(pk, half.min(id / 2), &cs, &sn);
                }
                let n_vis = (pos + 1) / kp;
                let n_top = c.budget / kp;
                let picked: Vec<usize> = if n_vis <= n_top {
                    (0..n_vis).collect()
                } else {
                    let iq = &mut b.iq[r * ihd..(r + 1) * ihd];
                    for h in 0..c.idx_h {
                        let q = &mut iq[h * id..(h + 1) * id];
                        ops::rmsnorm_w(q, &ix.q_norm, c.eps);
                        rope_apply(q, half.min(id / 2), &b.cs, &b.sn);
                    }
                    let w = 1.0 / (id as f32).sqrt();
                    let iq = &*iq;
                    let score: Vec<f32> = (0..n_vis)
                        .into_par_iter()
                        .map(|j| {
                            let pk = &pooled[j * id..(j + 1) * id];
                            let mut sc = 0.0f32;
                            for h in 0..c.idx_h {
                                sc += dot_f32(&iq[h * id..(h + 1) * id], pk).max(0.0) * w;
                            }
                            sc
                        })
                        .collect();
                    top_k_like_ggml(&score, n_top)
                };
                keep.clear();
                for j in picked {
                    keep.extend(j * kp..(j + 1) * kp);
                }
                keep.extend((0..(pos + 1) % kp).map(|m| pos - m));
                true
            }
        };

        // attention, one head per task, × sigmoid(gate)
        let (qr, kc, vc, keep) = (&b.qg[r * qw..(r + 1) * qw], &*kc, &*vc, &keep);
        let ncell = if sparse { keep.len() } else { pos + 1 };
        let cell = |i: usize| if sparse { keep[i] } else { i };
        b.att[r * nh * hd..(r + 1) * nh * hd].par_chunks_mut(hd).enumerate().for_each(|(h, oh)| {
            let q = &qr[h * 2 * hd..h * 2 * hd + hd];
            let g = h / (nh / nkv);
            let mut sc = vec![0.0f32; ncell];
            for (i, s) in sc.iter_mut().enumerate() {
                let p = cell(i);
                *s = dot_f32(q, &kc[p * kvd + g * hd..p * kvd + (g + 1) * hd]) * c.attn_scale;
            }
            ops::softmax(&mut sc);
            oh.fill(0.0);
            for (i, &w) in sc.iter().enumerate() {
                let p = cell(i);
                axpy(oh, w, &vc[p * kvd + g * hd..p * kvd + (g + 1) * hd]);
            }
            let gate = &qr[h * 2 * hd + hd..(h + 1) * 2 * hd];
            oh.iter_mut().zip(gate).for_each(|(v, &gv)| *v *= ops::sigmoid(gv));
        });
    }
    matmul(&t[l.o], &b.att, nh * hd, &mut b.out, e, nb)
}

/// the n-gram rows of one token (llm_graph_input_qwen4exp_ple::set_input): a missing predecessor
/// or an EOS cuts the window, and everything at or before the cut reads as EOS
fn ple_rows(p: &Ple, toks: &[i32], pos: usize, rows: &mut Vec<usize>) {
    let mut ctx = vec![0i64; p.ngram];
    ctx[0] = toks[pos] as i64;
    let mut cut = false;
    for s in 1..p.ngram {
        let tk = if cut || pos < s { -1 } else { toks[pos - s] as i64 };
        cut = cut || tk < 0 || tk == p.eos;
        ctx[s] = if cut { p.eos } else { tk };
    }
    rows.clear();
    for n in 2..=p.ngram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(p.mult[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(p.mult[j]);
        }
        for gi in 0..p.per_gram {
            let h = (n - 2) * p.per_gram + gi;
            rows.push((mixed % p.voc[h] + p.offs[h]) as usize);
        }
    }
}

/// the PLE layer: hashed n-gram embedding, gated per hc stream against the residual, plus a causal
/// conv dilated by the n-gram size (build_ple); adds to b.res
fn ple_layer(t: &[Tensor], c: &Cfg, p: &Ple, st: &mut State, b: &mut Bufs, nb: usize, pos0: usize) -> Result<(), String> {
    let (e, hc, hcd) = (c.e, c.hc, c.hcd());
    let tab = &t[p.table];
    let stride = row_stride(tab.typ, p.dim as u64) as usize;
    let mut rows = Vec::with_capacity(p.n_heads);
    for r in 0..nb {
        ple_rows(p, &st.toks, pos0 + r, &mut rows);
        for (h, &row) in rows.iter().enumerate() {
            let out = &mut b.emb[r * e + h * p.dim..r * e + (h + 1) * p.dim];
            if !dequantize_row(tab.typ, &tab.data[row * stride..(row + 1) * stride], out) {
                return Err(format!("qwen4exp: PLE table type {} is not supported", type_name(tab.typ)));
            }
        }
        if p.scale != 1.0 {
            b.emb[r * e..(r + 1) * e].iter_mut().for_each(|v| *v *= p.scale);
        }
    }
    matmul(&t[p.key], &b.emb, e, &mut b.pkey, hcd, nb)?;
    matmul(&t[p.value], &b.emb, e, &mut b.pval, e, nb)?;
    let hist_n = (p.kconv - 1) * p.ngram;
    let isq = 1.0 / (e as f32).sqrt();
    for r in 0..nb {
        let key = &mut b.pkey[r * hcd..(r + 1) * hcd];
        let qry = &mut b.xn[r * hcd..(r + 1) * hcd];
        qry.copy_from_slice(&b.res[r * hcd..(r + 1) * hcd]);
        let val = &b.pval[r * e..(r + 1) * e];
        let gated = &mut b.gate[r * hcd..(r + 1) * hcd];
        for s in 0..hc {
            let sl = s * e..(s + 1) * e;
            ops::rmsnorm_w(&mut key[sl.clone()], &p.norm_key[sl.clone()], c.eps);
            ops::rmsnorm_w(&mut qry[sl.clone()], &p.norm_query[sl.clone()], c.eps);
            let sc: f32 = key[sl.clone()].iter().zip(&qry[sl.clone()]).map(|(a, b)| a * b).sum::<f32>() * isq;
            let sgn = if sc > 0.0 {
                1.0
            } else if sc < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gt = ops::sigmoid(sgn * sc.abs().max(1e-6).sqrt());
            gated[sl].iter_mut().zip(val).for_each(|(g, &v)| *g = v * gt);
        }
        // normalized per stream, then the dilated depthwise conv over the history
        let nrm = &mut b.xn[r * hcd..(r + 1) * hcd];
        nrm.copy_from_slice(gated);
        for s in 0..hc {
            ops::rmsnorm_w(&mut nrm[s * e..(s + 1) * e], &p.norm_conv[s * e..(s + 1) * e], c.eps);
        }
        let hist = &mut st.ple_hist;
        let res = &mut b.res[r * hcd..(r + 1) * hcd];
        for ch in 0..hcd {
            let w = &p.conv[ch * p.kconv..(ch + 1) * p.kconv];
            let mut sum = 0.0f32;
            for k in 0..p.kconv {
                let back = (p.kconv - 1 - k) * p.ngram;
                let x = if back == 0 { nrm[ch] } else { hist[(hist_n - back) * hcd + ch] };
                sum += x * w[k];
            }
            res[ch] += gated[ch] + ops::silu(sum);
        }
        if hist_n > 0 {
            hist.copy_within(hcd.., 0);
            hist[(hist_n - 1) * hcd..].copy_from_slice(nrm);
        }
    }
    Ok(())
}
