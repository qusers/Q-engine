
#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

// Flattened by active (Q atom, state) with `lam` pre-multiplied into `q`, `c12`,
// `c6`, `k_rep`, `k_att` at `sync_q` time (24 bytes; zero per-pair `lam` multiply).
struct QpQState {
    uint atom;
    uint lj_row;
    float q;
    float qf;
    float sigma_qi;
    uint pad0;
};

struct QpLj {
    float c12;
    float c6;
    float rlj2;
    float inv_rlj;
};

struct QpSoft {
    float k_rep;
    float k_att;
};

struct QpPartner {
    uint atom;
    uint ctyp;
    float qj_abs;
    uint pad;
};

// Active (Q atom, state) water parameters with `lam` pre-multiplied (64 bytes).
struct QwQState {
    uint atom;
    uint h_has_lj;
    float o_c12;
    float o_c6;
    float o_rlj2;
    float o_inv_rlj;
    float o_k_rep;
    float o_k_att;
    float o_qq;
    float o_rq2;
    float o_inv_rq;
    float o_k_el;
    float h_qq;
    float h_rq2;
    float h_inv_rq;
    float h_k_el;
};

struct QUniforms {
    uint natom;
    uint n_qp_q;
    uint n_qp_partners;
    uint n_qp_types;
    uint n_qw_q;
    uint n_qw_waters;
    uint n_qw_o_sg;
    uint n_qw_sg;
    uint n_q_reduce;
    uint n_qw_h_base;
    uint any_h_has_lj;
    uint pad0;
};

static inline void sum3(thread float3 &h, thread float3 &l, float3 t) {
    float3 s = h + t;
    float3 b = s - h;
    l += (h - (s - b)) + (t - b);
    h = s;
}

static inline float3 shfl_down3(float3 v, ushort off) {
    return float3(simd_shuffle_down(v.x, off),
                  simd_shuffle_down(v.y, off),
                  simd_shuffle_down(v.z, off));
}

// Compensated binary-tree reduction across a SIMD group into lane 0.
static inline void simd_reduce3_hl(thread float3 &h, thread float3 &l, ushort simd_w) {
    for (ushort off = simd_w >> 1; off > 0; off >>= 1) {
        float3 oh = shfl_down3(h, off);
        float3 ol = shfl_down3(l, off);
        sum3(h, l, oh);
        l += ol;
    }
}

// Cancellation-free Gapsys LJ radial force factor dV/dr/r (s = 1 - r/r_lj).
// Coefficients `c12`, `c6`, `k_rep`, `k_att` already include the state `lam`.
static inline float gapsys_lj_dv(float r2, float ir2, float ir,
                                 float c12, float c6, float rlj2, float inv_rlj,
                                 float k_rep, float k_att) {
    if (c12 == 0.0f && c6 == 0.0f) {
        return 0.0f;
    }
    if (r2 < rlj2) {
        float u_s = 1.0f - (r2 * ir) * inv_rlj;
        if (u_s < 0.0f) {
            u_s = 0.0f;
        }
        return (-(12.0f + 156.0f * u_s) * k_rep + (6.0f + 42.0f * u_s) * k_att) * ir;
    }
    float ir6 = ir2 * ir2 * ir2;
    float va = c12 * (ir6 * ir6);
    float vb = c6 * ir6;
    return (-12.0f * va + 6.0f * vb) * ir2;
}

// Cancellation-free Gapsys Coulomb radial force factor dV/dr/r (s = 1 - r/r_q).
// Coefficients `qq`, `k_el` already include the state `lam`.
static inline float gapsys_el_dv_pre(float r2, float ir2, float ir,
                                     float qq, float rq2, float inv_rq, float k_el) {
    if (qq == 0.0f) {
        return 0.0f;
    }
    if (r2 < rq2) {
        float u_s = 1.0f - (r2 * ir) * inv_rq;
        if (u_s < 0.0f) {
            u_s = 0.0f;
        }
        return -(1.0f + 2.0f * u_s) * k_el * ir;
    }
    return -(qq * ir) * ir2;
}

// Shared Q-solute pair force evaluation (exact Newton's 3rd law pair force).
static inline float3 qp_pair_force(float3 hj, float qj, float qj_abs,
                                   float3 hi, float qq_q, float qf, float sigma_qi,
                                   QpLj l, bool need_soft, QpSoft sf) {
    float3 dx = hj - hi;
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    float dv_lj = 0.0f;
    if (l.c12 != 0.0f || l.c6 != 0.0f) {
        if (need_soft) {
            float u_s = 1.0f - (r2 * ir) * l.inv_rlj;
            if (u_s < 0.0f) {
                u_s = 0.0f;
            }
            dv_lj = (-(12.0f + 156.0f * u_s) * sf.k_rep
                     + (6.0f + 42.0f * u_s) * sf.k_att) * ir;
        } else {
            float ir6 = ir2 * ir2 * ir2;
            float va = l.c12 * (ir6 * ir6);
            float vb = l.c6 * ir6;
            dv_lj = (-12.0f * va + 6.0f * vb) * ir2;
        }
    }
    float qq = qq_q * qj;
    float dv_el = 0.0f;
    if (qq != 0.0f) {
        if (qf > 0.0f) {
            float rq = qf * (1.0f + sigma_qi * qj_abs);
            if (r2 < rq * rq) {
                float inv_rq = 1.0f / rq;
                float u_s = 1.0f - (r2 * ir) * inv_rq;
                if (u_s < 0.0f) {
                    u_s = 0.0f;
                }
                dv_el = -qq * (1.0f + 2.0f * u_s) * (inv_rq * inv_rq) * ir;
            } else {
                dv_el = -(qq * ir) * ir2;
            }
        } else {
            dv_el = -(qq * ir) * ir2;
        }
    }
    return (dv_lj + dv_el) * dx;
}

// 1a. Partner-parallel Gapsys Q-solute forces (writes `q_out[patom]`).
// `partners` are sorted by `(ctyp, atom)` so SIMD lanes broadcast uniform `lj_row[ctyp]`.
kernel void qp_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                             const device QpQState *qstates [[buffer(1)]],
                             const device QpLj *qp_lj [[buffer(2)]],
                             const device QpSoft *qp_soft [[buffer(3)]],
                             const device QpPartner *partners [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QpQState sh_qs[64u];
    threadgroup float3 sh_hi[64u];

    uint tid = tg_id * 64u + ltid;
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u;
    uint ctyp = 0u;
    float qj_abs = 0.0f;
    float3 hj = float3(0.0f);
    float qj = 0.0f;
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        qj_abs = pt.qj_abs;
        float4 aj0 = atoms_f4[patom];
        hj = aj0.xyz;
        qj = aj0.w;
    }
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 64u) {
        uint tile_n = min(64u, qu.n_qp_q - k0);
        if (ltid < tile_n) {
            QpQState qa = qstates[k0 + ltid];
            sh_qs[ltid] = qa;
            sh_hi[ltid] = atoms_f4[qa.atom].xyz;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint m = 0u; m < tile_n; m++) {
                QpQState qa = sh_qs[m];
                uint idx = qa.lj_row * qu.n_qp_types + ctyp;
                QpLj l = qp_lj[idx];
                float3 dx = hj - sh_hi[m];
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                bool need_soft = (l.c12 != 0.0f || l.c6 != 0.0f) && (r2 < l.rlj2);
                QpSoft sf = need_soft ? qp_soft[idx] : QpSoft{0.0f, 0.0f};
                float3 f = qp_pair_force(hj, qj, qj_abs, sh_hi[m], qa.q, qa.qf, qa.sigma_qi,
                                         l, need_soft, sf);
                sum3(gh, gl, f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device float *r = q_out + 8u * patom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// 1b. Q-state-parallel Gapsys Q-solute forces (128-thread TG per Q-state `k`,
// writes `qp_part[k]`). Stages `lj_row` and `soft_row` into TG memory when `n_qp_types <= 64`.
kernel void qp_q_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                               const device QpQState *qstates [[buffer(1)]],
                               const device QpLj *qp_lj [[buffer(2)]],
                               const device QpSoft *qp_soft [[buffer(3)]],
                               const device QpPartner *partners [[buffer(4)]],
                               device float *qp_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               uint ltid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_id [[simdgroup_index_in_threadgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup QpLj sh_lj[64u];
    threadgroup QpSoft sh_soft[64u];
    threadgroup float3 sh_h[4u];
    threadgroup float3 sh_l[4u];
    if (k >= qu.n_qp_q) {
        return;
    }
    QpQState qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    uint base = qa.lj_row * qu.n_qp_types;
    bool lj_cached = qu.n_qp_types <= 64u;
    if (lj_cached && ltid < qu.n_qp_types) {
        sh_lj[ltid] = qp_lj[base + ltid];
        sh_soft[ltid] = qp_soft[base + ltid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 gh = float3(0.0f), gl = float3(0.0f);
    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        float4 aj0 = atoms_f4[pt.atom];
        QpLj l = lj_cached ? sh_lj[pt.ctyp] : qp_lj[base + pt.ctyp];
        float3 dx = aj0.xyz - hi;
        float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
        bool need_soft = (l.c12 != 0.0f || l.c6 != 0.0f) && (r2 < l.rlj2);
        QpSoft sf = need_soft
            ? (lj_cached ? sh_soft[pt.ctyp] : qp_soft[base + pt.ctyp])
            : QpSoft{0.0f, 0.0f};
        float3 f = qp_pair_force(aj0.xyz, aj0.w, pt.qj_abs, hi, qa.q, qa.qf, qa.sigma_qi,
                                 l, need_soft, sf);
        sum3(gh, gl, -f);
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_h[simd_id] = gh;
        sh_l[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_h[0], tl = sh_l[0];
        for (uint s = 1u; s < 4u; s++) {
            sum3(th, tl, sh_h[s]);
            tl += sh_l[s];
        }
        device float *dst = qp_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// 2a. Water-atom-parallel Gapsys Q-water forces (writes `q_out[watom]`).
// O atoms live in the first `n_qw_o_sg` TGs; H1/H2 atoms in the remaining TGs.
kernel void qw_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                             const device QwQState *qstates [[buffer(1)]],
                             const device QpLj *qw_h_lj [[buffer(2)]],
                             const device QpSoft *qw_h_soft [[buffer(3)]],
                             const device uint *qw_atoms [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQState sh_qs[64u];
    threadgroup float4 sh_hq[64u];
    threadgroup float3 sh_hi[64u];

    uint tid = tg_id * 64u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = active ? atoms_f4[watom].xyz : float3(0.0f);
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (is_o) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 64u) {
            uint tile_n = min(64u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQState qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQState qa = sh_qs[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (!(r2 > 0.0f)) {
                        f = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                                   qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                                                   qa.o_k_rep, qa.o_k_att);
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                                       qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
                        f = (dv_lj + dv_el) * dx;
                    }
                    sum3(gh, gl, f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (qu.any_h_has_lj == 0u) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 64u) {
            uint tile_n = min(64u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                const device QwQState &qa = qstates[k0 + ltid];
                sh_hq[ltid] = float4(qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    float4 hq = sh_hq[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (!(r2 > 0.0f)) {
                        f = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir, hq.x, hq.y, hq.z, hq.w);
                        f = dv_el * dx;
                    }
                    sum3(gh, gl, f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 64u) {
            uint tile_n = min(64u, qu.n_qw_q - k0);
            if (ltid < tile_n) {
                QwQState qa = qstates[k0 + ltid];
                sh_qs[ltid] = qa;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    QwQState qa = sh_qs[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float3 f;
                    if (!(r2 > 0.0f)) {
                        f = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                                       qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                        float dv_lj = 0.0f;
                        if (qa.h_has_lj != 0u) {
                            QpLj l = qw_h_lj[k0 + m];
                            QpSoft sf = qw_h_soft[k0 + m];
                            dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                                 l.c12, l.c6, l.rlj2, l.inv_rlj,
                                                 sf.k_rep, sf.k_att);
                        }
                        f = (dv_lj + dv_el) * dx;
                    }
                    sum3(gh, gl, f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (active) {
        device float *r = q_out + 8u * watom;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
        r[6] = 0.0f; r[7] = 0.0f;
    }
}

// 2b. Q-state-parallel Gapsys Q-water forces (128-thread TG per Q-state `k`,
// reads oxygen indices from `qw_atoms[0..n_qw_waters]` and writes `qw_part[k]`).
kernel void qw_q_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                               const device QwQState *qstates [[buffer(1)]],
                               const device QpLj *qw_h_lj [[buffer(2)]],
                               const device QpSoft *qw_h_soft [[buffer(3)]],
                               const device uint *qw_atoms [[buffer(4)]],
                               device float *qw_part [[buffer(5)]],
                               constant QUniforms &qu [[buffer(6)]],
                               uint k [[threadgroup_position_in_grid]],
                               uint ltid [[thread_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort simd_id [[simdgroup_index_in_threadgroup]],
                               ushort simd_w [[threads_per_simdgroup]]) {
    threadgroup float3 sh_h[4u];
    threadgroup float3 sh_l[4u];
    if (k >= qu.n_qw_q) {
        return;
    }
    QwQState qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    bool h_lj = qa.h_has_lj != 0u;
    QpLj hl = h_lj ? qw_h_lj[k] : QpLj{0.0f, 0.0f, 0.0f, 0.0f};
    QpSoft hsf = h_lj ? qw_h_soft[k] : QpSoft{0.0f, 0.0f};

    float3 gh = float3(0.0f), gl = float3(0.0f);
    for (uint j = ltid; j < qu.n_qw_waters; j += 128u) {
        uint o = qw_atoms[j];
        // Oxygen site
        {
            float3 dx = atoms_f4[o].xyz - hi;
            float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
            float3 f;
            if (!(r2 > 0.0f)) {
                f = float3(NAN);
            } else {
                float ir = rsqrt(r2);
                float ir2 = ir * ir;
                float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                           qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                                           qa.o_k_rep, qa.o_k_att);
                float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                               qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
                f = (dv_lj + dv_el) * dx;
            }
            sum3(gh, gl, -f);
        }
        // H1 and H2 sites
        for (uint h = 1u; h <= 2u; h++) {
            float3 dx = atoms_f4[o + h].xyz - hi;
            float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
            float3 f;
            if (!(r2 > 0.0f)) {
                f = float3(NAN);
            } else {
                float ir = rsqrt(r2);
                float ir2 = ir * ir;
                float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                               qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
                float dv_lj = h_lj
                    ? gapsys_lj_dv(r2, ir2, ir, hl.c12, hl.c6, hl.rlj2, hl.inv_rlj,
                                   hsf.k_rep, hsf.k_att)
                    : 0.0f;
                f = (dv_lj + dv_el) * dx;
            }
            sum3(gh, gl, -f);
        }
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_h[simd_id] = gh;
        sh_l[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_h[0], tl = sh_l[0];
        for (uint s = 1u; s < 4u; s++) {
            sum3(th, tl, sh_h[s]);
            tl += sh_l[s];
        }
        device float *dst = qw_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Phase 2 Q-atom reduction (for `submit_step` path): sums the up to 4 per-Q-state
// partials (`qp0, qp1, qw0, qw1`) into Q-atom slots of `q_out`.
kernel void q_reduce_gapsys(const device uint4 *q_reduce_slots [[buffer(0)]],
                            const device uint *q_reduce_atoms [[buffer(1)]],
                            const device float *qp_part [[buffer(2)]],
                            const device float *qw_part [[buffer(3)]],
                            device float *q_out [[buffer(4)]],
                            constant QUniforms &qu [[buffer(5)]],
                            uint idx [[thread_position_in_grid]]) {
    if (idx >= qu.n_q_reduce) {
        return;
    }
    uint atom = q_reduce_atoms[idx];
    uint4 qs = q_reduce_slots[idx];
    float3 qgh = float3(0.0f), qgl = float3(0.0f);
    if (qs.x != 0xffffffffu) {
        const device float *p = qp_part + 8u * qs.x;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.y != 0xffffffffu) {
        const device float *p = qp_part + 8u * qs.y;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.z != 0xffffffffu) {
        const device float *p = qw_part + 8u * qs.z;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.w != 0xffffffffu) {
        const device float *p = qw_part + 8u * qs.w;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    device float *qr = q_out + 8u * atom;
    qr[0] = qgh.x; qr[1] = qgh.y; qr[2] = qgh.z;
    qr[3] = qgl.x; qr[4] = qgl.y; qr[5] = qgl.z;
    qr[6] = 0.0f;  qr[7] = 0.0f;
}

// ---------------------------------------------------------------------------
// Stage PQ: Single-Pass 64-bit Fixed-Point (`2^35` + `2^28` spill) Gapsys Q-Pair Kernels
// ---------------------------------------------------------------------------
// Matches `q_beutler.metal` / `q_linear.metal` precision: 48-bit `(hi + lo)`
// displacements and branchless `2^13 + 2^22 = 2^35` fixed-point sums into `q_out`
// and L1-resident `q_f_acc` (exact `0.000e+00` net internal force; rare `|f|_1 > 256`
// terms spill to 64-bit `f_acc` at `2^28`, and `|f| > 1e9` or nonfinite/overlap
// flags `nonfinite_flag` + `NAN` for clean CPU f64 fallback).

constant float Q_ACC_SCALE = 268435456.0f;
constant float Q_ACC_MAX = 1.0e9f;
constant float G_Q_HI_SCALE = 8192.0f;
constant float G_Q_HI_INV = 1.0f / 8192.0f;
constant float G_Q35_SCALE = 34359738368.0f;
constant float G_Q35_INV = 1.0f / 34359738368.0f;

static inline bool q_f_quant3(float3 v, thread long3 &q) {
    if (!(isfinite(v.x) && isfinite(v.y) && isfinite(v.z)
          && fabs(v.x) <= Q_ACC_MAX && fabs(v.y) <= Q_ACC_MAX && fabs(v.z) <= Q_ACC_MAX)) {
        return false;
    }
    q = long3(long(rint(v.x * Q_ACC_SCALE)),
              long(rint(v.y * Q_ACC_SCALE)),
              long(rint(v.z * Q_ACC_SCALE)));
    return true;
}

static inline void q_f_acc_add1(device atomic_uint *f_acc, uint idx, long q) {
    if (q == 0L) {
        return;
    }
    ulong uq = ulong(q);
    uint lo = uint(uq & 0xffffffffull);
    uint hi = uint(uq >> 32u);
    uint old_lo = atomic_fetch_add_explicit(f_acc + 2u * idx, lo, memory_order_relaxed);
    uint carry = ((old_lo + lo) < old_lo) ? 1u : 0u;
    uint hi_add = hi + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(f_acc + 2u * idx + 1u, hi_add, memory_order_relaxed);
    }
}

static inline void q_f_acc_add3(device atomic_uint *f_acc, uint atom, long3 q) {
    uint base = 3u * atom;
    q_f_acc_add1(f_acc, base + 0u, q.x);
    q_f_acc_add1(f_acc, base + 1u, q.y);
    q_f_acc_add1(f_acc, base + 2u, q.z);
}

// Cold-path spillover for `|f|_1 > 256` or nonfinite `f`: kept out-of-line so the
// hot inner loop never pays register pressure for `long(float)` or `f_acc` atomics.
__attribute__((noinline))
static bool q_spill_pair(float3 f,
                         uint atom_j,
                         uint atom_i,
                         device atomic_uint *f_acc,
                         device atomic_uint *nonfinite_flag) {
    long3 ql;
    if (!q_f_quant3(f, ql)) {
        atomic_fetch_or_explicit(nonfinite_flag, 1u, memory_order_relaxed);
        return true;
    }
    q_f_acc_add3(f_acc, atom_j, ql);
    q_f_acc_add3(f_acc, atom_i, -ql);
    return false;
}

static inline void q_write_acc35(device float *q_out, uint atom,
                                 long3 acc35, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 gh = float3(fxf, fyf, fzf) * G_Q35_INV;
    float3 gl = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * G_Q35_INV;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
}

static inline void q_flush_acc35(device float *q_out, uint atom,
                                 long3 acc35, bool first_tile, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc35.x), fyf = float(acc35.y), fzf = float(acc35.z);
    float3 ah = float3(fxf, fyf, fzf) * G_Q35_INV;
    float3 al = float3(float(acc35.x - long(fxf)),
                       float(acc35.y - long(fyf)),
                       float(acc35.z - long(fzf))) * G_Q35_INV;
    if (first_tile) {
        r[0] = ah.x; r[1] = ah.y; r[2] = ah.z;
        r[3] = al.x; r[4] = al.y; r[5] = al.z;
        r[6] = 0.0f; r[7] = 0.0f;
    } else {
        float3 gh = float3(r[0], r[1], r[2]);
        float3 gl = float3(r[3], r[4], r[5]);
        sum3(gh, gl, ah);
        gl += al;
        r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
        r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    }
}

__attribute__((noinline))
static float qp_soft_dv(float r2, float ir2, float ir,
                        uint k_idx, uint lj_idx, float qj, float qj_abs,
                        const device QpQState *qstates,
                        const device QpLj *qp_lj,
                        const device QpSoft *qp_soft) {
    QpQState qa = qstates[k_idx];
    QpLj l = qp_lj[lj_idx];
    bool need_soft = (l.c12 != 0.0f || l.c6 != 0.0f) && (r2 < l.rlj2);
    QpSoft sf = need_soft ? qp_soft[lj_idx] : QpSoft{0.0f, 0.0f};
    float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                               l.c12, l.c6, l.rlj2, l.inv_rlj,
                               sf.k_rep, sf.k_att);
    float qq = qa.q * qj;
    float dv_el = 0.0f;
    if (qq != 0.0f) {
        if (qa.qf > 0.0f) {
            float rq = qa.qf * (1.0f + qa.sigma_qi * qj_abs);
            if (r2 < rq * rq) {
                float inv_rq = 1.0f / rq;
                float u_s = 1.0f - (r2 * ir) * inv_rq;
                if (u_s < 0.0f) u_s = 0.0f;
                dv_el = -qq * (1.0f + 2.0f * u_s) * (inv_rq * inv_rq) * ir;
            } else {
                dv_el = -(qq * ir) * ir2;
            }
        } else {
            dv_el = -(qq * ir) * ir2;
        }
    }
    return dv_lj + dv_el;
}

__attribute__((noinline))
static float qw_soft_o_dv(float r2, float ir2, float ir,
                          uint k_idx,
                          const device QwQState *qstates) {
    QwQState qa = qstates[k_idx];
    return gapsys_lj_dv(r2, ir2, ir,
                        qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                        qa.o_k_rep, qa.o_k_att)
         + gapsys_el_dv_pre(r2, ir2, ir,
                            qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
}

__attribute__((noinline))
static float qw_soft_h_dv(float r2, float ir2, float ir,
                          uint k_idx,
                          const device QwQState *qstates) {
    QwQState qa = qstates[k_idx];
    return gapsys_el_dv_pre(r2, ir2, ir, qa.h_qq, qa.h_rq2, qa.h_inv_rq, qa.h_k_el);
}

__attribute__((noinline))
static float qw_h_lj_dv(float r2, float ir2, float ir,
                        uint k_idx,
                        const device QwQState *qstates,
                        const device QpLj *qw_h_lj,
                        const device QpSoft *qw_h_soft) {
    if (qstates[k_idx].h_has_lj == 0u) {
        return 0.0f;
    }
    QpLj hl = qw_h_lj[k_idx];
    QpSoft hsf = qw_h_soft[k_idx];
    return gapsys_lj_dv(r2, ir2, ir, hl.c12, hl.c6, hl.rlj2, hl.inv_rlj, hsf.k_rep, hsf.k_att);
}

// 1-pass Gapsys Q-solute forces (128-thread TG = 4 SIMD groups: 2 partner halves of
// 32 partners x 2-way split over 128-state Q tile -> 196 warps, 1 tile on thrombin,
// 49 staggered `q_f_acc` flushes/Q-state; 48-bit `hi+lo` `dx`, `2^13 + 2^22 = 2^35`
// fixed-point with L1 cap `256.0` and `2^28` spillover).
kernel void qp_forces_gapsys_1pass(const device Atom *atoms [[buffer(0)]],
                                   const device QpQState *qstates [[buffer(1)]],
                                   const device float2 *qp_lj2 [[buffer(2)]],
                                   const device float *qp_rsoft2 [[buffer(3)]],
                                   const device QpLj *qp_lj [[buffer(4)]],
                                   const device QpSoft *qp_soft [[buffer(5)]],
                                   const device QpPartner *partners [[buffer(6)]],
                                   device float *q_out [[buffer(7)]],
                                   device atomic_uint *f_acc [[buffer(8)]],
                                   device atomic_uint *nonfinite_flag [[buffer(9)]],
                                   constant QUniforms &qu [[buffer(10)]],
                                   const device ushort *q_atom_reduce_idx [[buffer(11)]],
                                   device atomic_uint *q_f_acc [[buffer(12)]],
                                   uint tg_id [[threadgroup_position_in_grid]],
                                   uint ltid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_hi_q[128u];     // [hi.xyz, q]
    threadgroup float4 sh_lo_rs2[128u];   // [lo.xyz, rsoft2]
    threadgroup uint sh_ljrow[128u];
    threadgroup long sh_qx[2u * 128u];    // reused after tile loop for partner reduction
    threadgroup long sh_qy[2u * 128u];
    threadgroup long sh_qz[2u * 128u];
    threadgroup uchar sh_pnan[128u];

    uint half_id = uint(sg_id) >> 1u;
    uint qsplit = uint(sg_id) & 1u;
    uint tid = tg_id * 64u + half_id * 32u + uint(lane);
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u, ctyp = 0u;
    float qj_abs = 0.0f, qj = 0.0f;
    float3 hj = float3(0.0f), lj = float3(0.0f);
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        qj_abs = pt.qj_abs;
        Atom aj = atoms[patom];
        hj = float3(aj.hi);
        lj = float3(aj.lo);
        qj = aj.q;
    }
    long3 acc_tot = long3(0L);
    bool had_nan = false;

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qp_q - k0);
        if (ltid < tn) {
            QpQState qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_ljrow[ltid] = qa.lj_row;
            sh_hi_q[ltid] = float4(float3(ai.hi), qa.q);
            sh_lo_rs2[ltid] = float4(float3(ai.lo), qp_rsoft2[k0 + ltid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 acc_hi = int3(0), acc_lo = int3(0);
        for (uint m = qsplit; m < tn; m += 2u) {
            float4 hq = sh_hi_q[m];
            float4 lrs = sh_lo_rs2[m];
            int3 qh = int3(0), ql = int3(0);
            if (active) {
                uint idx = sh_ljrow[m] * qu.n_qp_types + ctyp;
                float2 lj2 = qp_lj2[idx];
                float3 dx = (hj - hq.xyz) + (lj - lrs.xyz);
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                float ir = rsqrt(r2);
                float ir2 = ir * ir;
                float dv;
                if (r2 >= lrs.w) {
                    float ir6 = ir2 * ir2 * ir2;
                    dv = (-12.0f * lj2.x * (ir6 * ir6) + 6.0f * lj2.y * ir6 - (hq.w * qj) * ir) * ir2;
                } else {
                    dv = qp_soft_dv(r2, ir2, ir, k0 + m, idx, qj, qj_abs, qstates, qp_lj, qp_soft);
                }
                float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                    float3 fh = rint(f * G_Q_HI_SCALE);
                    qh = int3(fh);
                    ql = int3(rint((f - fh * G_Q_HI_INV) * G_Q35_SCALE));
                    acc_hi += qh;
                    acc_lo += ql;
                } else {
                    had_nan |= q_spill_pair(f, patom, qstates[k0 + m].atom, f_acc, nonfinite_flag);
                }
            }
            int shx = simd_sum(qh.x), shy = simd_sum(qh.y), shz = simd_sum(qh.z);
            int slx = simd_sum(ql.x), sly = simd_sum(ql.y), slz = simd_sum(ql.z);
            if (lane == 0u) {
                uint slot = half_id * 128u + m;
                sh_qx[slot] = (long(shx) << 22) + long(slx);
                sh_qy[slot] = (long(shy) << 22) + long(sly);
                sh_qz[slot] = (long(shz) << 22) + long(slz);
            }
        }
        acc_tot += (long3(acc_hi) << 22) + long3(acc_lo);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
            long3 tot = long3(sh_qx[m] + sh_qx[128u + m],
                              sh_qy[m] + sh_qy[128u + m],
                              sh_qz[m] + sh_qz[128u + m]);
            q_f_acc_add3(q_f_acc, qidx, -tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    sh_qx[ltid] = acc_tot.x;
    sh_qy[ltid] = acc_tot.y;
    sh_qz[ltid] = acc_tot.z;
    sh_pnan[ltid] = uchar(had_nan);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qsplit == 0u && active) {
        uint s0 = half_id * 64u + uint(lane);
        uint s1 = s0 + 32u;
        long3 tot = long3(sh_qx[s0] + sh_qx[s1],
                          sh_qy[s0] + sh_qy[s1],
                          sh_qz[s0] + sh_qz[s1]);
        bool any_nan = (sh_pnan[s0] | sh_pnan[s1]) != 0u;
        q_write_acc35(q_out, patom, tot, any_nan);
    }
}

// 1-pass whole-water Gapsys Q-water forces (128-thread TG = 4 SIMD groups sharing
// 32 waters, splitting the 128-state Q tile 4 ways -> 128 warps on thrombin;
// 48-bit `hi+lo` `dx`, `2^13 + 2^22 = 2^35` fixed-point with L1 cap `256.0` and
// reused `sh_qx/qy/qz[128]` for O/H1/H2 reduction keeping TG memory <= 9.4 KB).
kernel void qw_forces_gapsys_1pass(const device Atom *atoms [[buffer(0)]],
                                   const device QwQState *qstates [[buffer(1)]],
                                   const device QpLj *qw_h_lj [[buffer(2)]],
                                   const device QpSoft *qw_h_soft [[buffer(3)]],
                                   const device uint *qw_atoms [[buffer(4)]],
                                   device float *q_out [[buffer(5)]],
                                   device atomic_uint *f_acc [[buffer(6)]],
                                   device atomic_uint *nonfinite_flag [[buffer(7)]],
                                   constant QUniforms &qu [[buffer(8)]],
                                   const device ushort *q_atom_reduce_idx [[buffer(9)]],
                                   device atomic_uint *q_f_acc [[buffer(10)]],
                                   uint tg_id [[threadgroup_position_in_grid]],
                                   uint ltid [[thread_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]],
                                   ushort sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 sh_o[128u];    // [o_c12, o_c6, o_qq, max(o_rlj2, o_rq2)]
    threadgroup float2 sh_h[128u];    // [h_qq, h_rq2]
    threadgroup float sh_hix[128u];
    threadgroup float sh_hiy[128u];
    threadgroup float sh_hiz[128u];
    threadgroup float sh_lox[128u];
    threadgroup float sh_loy[128u];
    threadgroup float sh_loz[128u];
    threadgroup long sh_qx[128u];     // Q-atom tile sums, then reused for O/H1/H2 reduction
    threadgroup long sh_qy[128u];
    threadgroup long sh_qz[128u];
    threadgroup uchar sh_wnan[128u];

    uint w = tg_id * 32u + uint(lane);
    bool active = w < qu.n_qw_waters;
    uint o = active ? qw_atoms[w] : 0u;
    float3 ho = float3(0.0f), lo = float3(0.0f);
    float3 hh1 = float3(0.0f), lh1 = float3(0.0f);
    float3 hh2 = float3(0.0f), lh2 = float3(0.0f);
    if (active) {
        Atom a0 = atoms[o];
        Atom a1 = atoms[o + 1u];
        Atom a2 = atoms[o + 2u];
        ho = float3(a0.hi); lo = float3(a0.lo);
        hh1 = float3(a1.hi); lh1 = float3(a1.lo);
        hh2 = float3(a2.hi); lh2 = float3(a2.lo);
    }
    bool any_h_lj = (qu.any_h_has_lj != 0u);

    for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qw_q - k0);
        if (ltid < tn) {
            QwQState qa = qstates[k0 + ltid];
            Atom ai = atoms[qa.atom];
            sh_hix[ltid] = ai.hi.x; sh_hiy[ltid] = ai.hi.y; sh_hiz[ltid] = ai.hi.z;
            sh_lox[ltid] = ai.lo.x; sh_loy[ltid] = ai.lo.y; sh_loz[ltid] = ai.lo.z;
            sh_o[ltid] = float4(qa.o_c12, qa.o_c6, qa.o_qq, max(qa.o_rlj2, qa.o_rq2));
            sh_h[ltid] = float2(qa.h_qq, qa.h_rq2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 ao_h = int3(0), ao_l = int3(0);
        int3 ah1_h = int3(0), ah1_l = int3(0);
        int3 ah2_h = int3(0), ah2_l = int3(0);
        uchar nan_bits = 0u;

        for (uint m = uint(sg_id); m < tn; m += 4u) {
            float3 hi = float3(sh_hix[m], sh_hiy[m], sh_hiz[m]);
            float3 li = float3(sh_lox[m], sh_loy[m], sh_loz[m]);
            float4 om = sh_o[m];
            float2 hm = sh_h[m];
            int3 qht = int3(0), qlt = int3(0);
            if (active) {
                // Oxygen site
                {
                    float3 dx = (ho - hi) + (lo - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float dv;
                    if (r2 >= om.w) {
                        float ir6 = ir2 * ir2 * ir2;
                        dv = (-12.0f * om.x * (ir6 * ir6) + 6.0f * om.y * ir6 - om.z * ir) * ir2;
                    } else {
                        dv = qw_soft_o_dv(r2, ir2, ir, k0 + m, qstates);
                    }
                    float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * G_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * G_Q_HI_INV) * G_Q35_SCALE));
                        ao_h += qh; ao_l += ql;
                        qht = qh; qlt = ql;
                    } else if (q_spill_pair(f, o, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 1u;
                    }
                }
                // H1 site
                {
                    float3 dx = (hh1 - hi) + (lh1 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float dv;
                    if (r2 >= hm.y && !any_h_lj) {
                        dv = -(hm.x * ir) * ir2;
                    } else {
                        dv = (r2 >= hm.y)
                            ? (-(hm.x * ir) * ir2)
                            : qw_soft_h_dv(r2, ir2, ir, k0 + m, qstates);
                        if (any_h_lj) {
                            dv += qw_h_lj_dv(r2, ir2, ir, k0 + m, qstates, qw_h_lj, qw_h_soft);
                        }
                    }
                    float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * G_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * G_Q_HI_INV) * G_Q35_SCALE));
                        ah1_h += qh; ah1_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 1u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 2u;
                    }
                }
                // H2 site
                {
                    float3 dx = (hh2 - hi) + (lh2 - li);
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float dv;
                    if (r2 >= hm.y && !any_h_lj) {
                        dv = -(hm.x * ir) * ir2;
                    } else {
                        dv = (r2 >= hm.y)
                            ? (-(hm.x * ir) * ir2)
                            : qw_soft_h_dv(r2, ir2, ir, k0 + m, qstates);
                        if (any_h_lj) {
                            dv += qw_h_lj_dv(r2, ir2, ir, k0 + m, qstates, qw_h_lj, qw_h_soft);
                        }
                    }
                    float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                    if ((fabs(f.x) + fabs(f.y) + fabs(f.z)) <= 256.0f) {
                        float3 fh = rint(f * G_Q_HI_SCALE);
                        int3 qh = int3(fh);
                        int3 ql = int3(rint((f - fh * G_Q_HI_INV) * G_Q35_SCALE));
                        ah2_h += qh; ah2_l += ql;
                        qht += qh; qlt += ql;
                    } else if (q_spill_pair(f, o + 2u, qstates[k0 + m].atom, f_acc, nonfinite_flag)) {
                        nan_bits |= 4u;
                    }
                }
            }
            int shx = simd_sum(qht.x), shy = simd_sum(qht.y), shz = simd_sum(qht.z);
            int slx = simd_sum(qlt.x), sly = simd_sum(qlt.y), slz = simd_sum(qlt.z);
            if (lane == 0u) {
                sh_qx[m] = (long(shx) << 22) + long(slx);
                sh_qy[m] = (long(shy) << 22) + long(sly);
                sh_qz[m] = (long(shz) << 22) + long(slz);
            }
        }
        sh_wnan[ltid] = nan_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            uint qidx = uint(q_atom_reduce_idx[qstates[k0 + m].atom]);
            q_f_acc_add3(q_f_acc, qidx, -long3(sh_qx[m], sh_qy[m], sh_qz[m]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool first_tile = (k0 == 0u);
        uchar nmask = (sg_id == 0u)
            ? (sh_wnan[uint(lane)] | sh_wnan[32u + uint(lane)]
               | sh_wnan[64u + uint(lane)] | sh_wnan[96u + uint(lane)])
            : 0u;
        {
            long3 v = (long3(ao_h) << 22) + long3(ao_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                q_flush_acc35(q_out, o, tot, first_tile, (nmask & 1u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            long3 v = (long3(ah1_h) << 22) + long3(ah1_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                q_flush_acc35(q_out, o + 1u, tot, first_tile, (nmask & 2u) != 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            long3 v = (long3(ah2_h) << 22) + long3(ah2_l);
            sh_qx[ltid] = v.x; sh_qy[ltid] = v.y; sh_qz[ltid] = v.z;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u && active) {
                uint l = uint(lane);
                long3 tot = long3(sh_qx[l] + sh_qx[32u + l] + sh_qx[64u + l] + sh_qx[96u + l],
                                  sh_qy[l] + sh_qy[32u + l] + sh_qy[64u + l] + sh_qy[96u + l],
                                  sh_qz[l] + sh_qz[32u + l] + sh_qz[64u + l] + sh_qz[96u + l]);
                q_flush_acc35(q_out, o + 2u, tot, first_tile, (nmask & 4u) != 0u);
            }
            if (k0 + 128u < qu.n_qw_q) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
