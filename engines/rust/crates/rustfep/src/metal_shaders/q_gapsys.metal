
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
// S3 Stage 1: Single-Pass Fixed-Point Gapsys Q-Pair Kernels
// ---------------------------------------------------------------------------
// Computes BOTH partner/water forces (exact 2-word `hi+lo` in `q_out`) and
// Q-atom reaction forces (accumulated via single-`int3` SIMD + TG reduction
// into `q_f_acc` at 2^35, 1 staggered atomic burst per TG per Q-state, exact
// `0.000e+00` net internal force; rare `|f| > 120` terms spill to 64-bit `f_acc`).

constant float Q_ACC_SCALE = 268435456.0f;
constant float Q_ACC_INV = 1.0f / 268435456.0f;
constant float Q_S18_SCALE = 262144.0f;
constant float Q_S18_INV = 1.0f / 262144.0f;
constant float Q_S17_SCALE = 131072.0f;
constant float Q_S17_INV = 1.0f / 131072.0f;
constant float Q_ACC_MAX = 1.0e9f;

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

// Cold-path spillover for `|f| > Q_LIM` or nonfinite `f`: kept out-of-line so the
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

static inline void q_write_long_s18(device float *q_out, uint atom,
                                    long3 acc18, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc18.x), fyf = float(acc18.y), fzf = float(acc18.z);
    float3 gh = float3(fxf, fyf, fzf) * Q_S18_INV;
    float3 gl = float3(float(acc18.x - long(fxf)),
                       float(acc18.y - long(fyf)),
                       float(acc18.z - long(fzf))) * Q_S18_INV;
    r[0] = gh.x; r[1] = gh.y; r[2] = gh.z;
    r[3] = gl.x; r[4] = gl.y; r[5] = gl.z;
    r[6] = 0.0f; r[7] = 0.0f;
}

static inline void q_flush_long_s17(device float *q_out, uint atom,
                                    long3 acc17, bool first_tile, bool had_nan) {
    device float *r = q_out + 8u * atom;
    if (had_nan) {
        r[0] = NAN; r[1] = NAN; r[2] = NAN;
        r[3] = 0.0f; r[4] = 0.0f; r[5] = 0.0f;
        r[6] = 0.0f; r[7] = 0.0f;
        return;
    }
    float fxf = float(acc17.x), fyf = float(acc17.y), fzf = float(acc17.z);
    float3 ah = float3(fxf, fyf, fzf) * Q_S17_INV;
    float3 al = float3(float(acc17.x - long(fxf)),
                       float(acc17.y - long(fyf)),
                       float(acc17.z - long(fzf))) * Q_S17_INV;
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
// same 49 atomic flushes/Q-state, post-loop staggered `q_f_acc` flush).
kernel void qp_forces_gapsys_1pass(const device float4 *atoms_f4 [[buffer(0)]],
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
    threadgroup float4 sh_qf[128u];
    threadgroup float sh_rs2[128u];
    threadgroup uint sh_atom[128u];
    threadgroup uint sh_qidx[128u];
    threadgroup uint sh_ljrow[128u];
    threadgroup int sh_qx[2u * 128u];
    threadgroup int sh_qy[2u * 128u];
    threadgroup int sh_qz[2u * 128u];
    threadgroup long sh_px[128u];
    threadgroup long sh_py[128u];
    threadgroup long sh_pz[128u];
    threadgroup uint sh_pnan[128u];

    uint half_id = uint(sg_id) >> 1u;
    uint qsplit = uint(sg_id) & 1u;
    uint tid = tg_id * 64u + half_id * 32u + uint(lane);
    bool active = tid < qu.n_qp_partners;
    uint patom = 0u, ctyp = 0u;
    float qj_abs = 0.0f, qj = 0.0f;
    float3 hj = float3(0.0f);
    if (active) {
        QpPartner pt = partners[tid];
        patom = pt.atom;
        ctyp = pt.ctyp;
        qj_abs = pt.qj_abs;
        float4 aj0 = atoms_f4[patom];
        hj = aj0.xyz;
        qj = aj0.w;
    }
    long3 acc_tot = long3(0L);
    bool had_nan = false;

    for (uint k0 = 0u; k0 < qu.n_qp_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qp_q - k0);
        if (ltid < tn) {
            QpQState qa = qstates[k0 + ltid];
            sh_atom[ltid] = qa.atom;
            sh_qidx[ltid] = uint(q_atom_reduce_idx[qa.atom]);
            sh_ljrow[ltid] = qa.lj_row;
            sh_qf[ltid] = float4(atoms_f4[qa.atom].xyz, qa.q);
            sh_rs2[ltid] = qp_rsoft2[k0 + ltid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 acc_tile = int3(0);
        for (uint m = qsplit; m < tn; m += 2u) {
            float4 qf4 = sh_qf[m];
            int3 qv = int3(0);
            if (active) {
                uint idx = sh_ljrow[m] * qu.n_qp_types + ctyp;
                float2 lj2 = qp_lj2[idx];
                float3 dx = hj - qf4.xyz;
                float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                float ir = rsqrt(r2);
                float ir2 = ir * ir;
                float f_mag;
                float dv;
                if (r2 >= sh_rs2[m]) {
                    float ir6 = ir2 * ir2 * ir2;
                    f_mag = (-12.0f * lj2.x * (ir6 * ir6) + 6.0f * lj2.y * ir6 - (qf4.w * qj) * ir) * ir;
                    dv = f_mag * ir;
                } else {
                    dv = qp_soft_dv(r2, ir2, ir, k0 + m, idx, qj, qj_abs, qstates, qp_lj, qp_soft);
                    f_mag = dv * (r2 * ir);
                }
                if (r2 > 0.0f && isfinite(r2) && fabs(f_mag) <= 120.0f) {
                    qv = int3(rint((dv * Q_S18_SCALE) * dx));
                    acc_tile += qv;
                } else {
                    float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                    had_nan |= q_spill_pair(f, patom, sh_atom[m], f_acc, nonfinite_flag);
                }
            }
            int sx = simd_sum(qv.x), sy = simd_sum(qv.y), sz = simd_sum(qv.z);
            if (lane == 0u) {
                uint slot = half_id * 128u + m;
                sh_qx[slot] = sx;
                sh_qy[slot] = sy;
                sh_qz[slot] = sz;
            }
        }
        acc_tot += long3(acc_tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            long3 tot = (long3(sh_qx[m], sh_qy[m], sh_qz[m])
                       + long3(sh_qx[128u + m], sh_qy[128u + m], sh_qz[128u + m])) << 17;
            q_f_acc_add3(q_f_acc, sh_qidx[m], -tot);
        }
        if (k0 + 128u < qu.n_qp_q) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    sh_px[ltid] = acc_tot.x;
    sh_py[ltid] = acc_tot.y;
    sh_pz[ltid] = acc_tot.z;
    sh_pnan[ltid] = uint(had_nan);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (qsplit == 0u && active) {
        uint s0 = half_id * 64u + uint(lane);
        uint s1 = s0 + 32u;
        long3 tot = long3(sh_px[s0] + sh_px[s1],
                          sh_py[s0] + sh_py[s1],
                          sh_pz[s0] + sh_pz[s1]);
        bool any_nan = (sh_pnan[s0] | sh_pnan[s1]) != 0u;
        q_write_long_s18(q_out, patom, tot, any_nan);
    }
}

// 1-pass whole-water Gapsys Q-water forces (128-thread TG = 4 SIMD groups sharing
// 32 waters, splitting the 128-state Q tile 4 ways -> 128 warps on thrombin instead
// of 32; post-loop staggered `q_f_acc` flush removes 64-bit atomics from inner loop).
kernel void qw_forces_gapsys_1pass(const device float4 *atoms_f4 [[buffer(0)]],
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
    threadgroup float3 sh_hi[128u];
    threadgroup uint sh_atom[128u];
    threadgroup uint sh_qidx[128u];
    threadgroup int sh_qx[128u];
    threadgroup int sh_qy[128u];
    threadgroup int sh_qz[128u];
    threadgroup int sh_wo[4u * 96u];
    threadgroup int sh_wh1[4u * 96u];
    threadgroup int sh_wh2[4u * 96u];
    threadgroup uint sh_wnan[4u * 32u];

    uint w = tg_id * 32u + uint(lane);
    bool active = w < qu.n_qw_waters;
    uint o = active ? qw_atoms[w] : 0u;
    float3 ho = active ? atoms_f4[o].xyz : float3(0.0f);
    float3 hh1 = active ? atoms_f4[o + 1u].xyz : float3(0.0f);
    float3 hh2 = active ? atoms_f4[o + 2u].xyz : float3(0.0f);
    bool any_h_lj = (qu.any_h_has_lj != 0u);

    for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 128u) {
        uint tn = min(128u, qu.n_qw_q - k0);
        if (ltid < tn) {
            QwQState qa = qstates[k0 + ltid];
            sh_atom[ltid] = qa.atom;
            sh_qidx[ltid] = uint(q_atom_reduce_idx[qa.atom]);
            sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            sh_o[ltid] = float4(qa.o_c12, qa.o_c6, qa.o_qq, max(qa.o_rlj2, qa.o_rq2));
            sh_h[ltid] = float2(qa.h_qq, qa.h_rq2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int3 ao = int3(0), ah1 = int3(0), ah2 = int3(0);
        uint nan_bits = 0u;
        for (uint m = uint(sg_id); m < tn; m += 4u) {
            float3 hi = sh_hi[m];
            float4 om = sh_o[m];
            float2 hm = sh_h[m];
            int3 qtot = int3(0);
            if (active) {
                // Oxygen site
                {
                    float3 dx = ho - hi;
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float f_mag, dv;
                    if (r2 >= om.w) {
                        float ir6 = ir2 * ir2 * ir2;
                        f_mag = (-12.0f * om.x * (ir6 * ir6) + 6.0f * om.y * ir6 - om.z * ir) * ir;
                        dv = f_mag * ir;
                    } else {
                        dv = qw_soft_o_dv(r2, ir2, ir, k0 + m, qstates);
                        f_mag = dv * (r2 * ir);
                    }
                    if (r2 > 0.0f && isfinite(r2) && fabs(f_mag) <= 120.0f) {
                        int3 q = int3(rint((dv * Q_S17_SCALE) * dx));
                        ao += q;
                        qtot = q;
                    } else {
                        float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                        if (q_spill_pair(f, o, sh_atom[m], f_acc, nonfinite_flag)) {
                            nan_bits |= 1u;
                        }
                    }
                }
                // H1 site
                {
                    float3 dx = hh1 - hi;
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float f_mag, dv;
                    if (r2 >= hm.y && !any_h_lj) {
                        f_mag = -(hm.x * ir) * ir;
                        dv = f_mag * ir;
                    } else {
                        dv = (r2 >= hm.y)
                            ? (-(hm.x * ir) * ir2)
                            : qw_soft_h_dv(r2, ir2, ir, k0 + m, qstates);
                        if (any_h_lj) {
                            dv += qw_h_lj_dv(r2, ir2, ir, k0 + m, qstates, qw_h_lj, qw_h_soft);
                        }
                        f_mag = dv * (r2 * ir);
                    }
                    if (r2 > 0.0f && isfinite(r2) && fabs(f_mag) <= 120.0f) {
                        int3 q = int3(rint((dv * Q_S17_SCALE) * dx));
                        ah1 += q;
                        qtot += q;
                    } else {
                        float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                        if (q_spill_pair(f, o + 1u, sh_atom[m], f_acc, nonfinite_flag)) {
                            nan_bits |= 2u;
                        }
                    }
                }
                // H2 site
                {
                    float3 dx = hh2 - hi;
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    float ir = rsqrt(r2);
                    float ir2 = ir * ir;
                    float f_mag, dv;
                    if (r2 >= hm.y && !any_h_lj) {
                        f_mag = -(hm.x * ir) * ir;
                        dv = f_mag * ir;
                    } else {
                        dv = (r2 >= hm.y)
                            ? (-(hm.x * ir) * ir2)
                            : qw_soft_h_dv(r2, ir2, ir, k0 + m, qstates);
                        if (any_h_lj) {
                            dv += qw_h_lj_dv(r2, ir2, ir, k0 + m, qstates, qw_h_lj, qw_h_soft);
                        }
                        f_mag = dv * (r2 * ir);
                    }
                    if (r2 > 0.0f && isfinite(r2) && fabs(f_mag) <= 120.0f) {
                        int3 q = int3(rint((dv * Q_S17_SCALE) * dx));
                        ah2 += q;
                        qtot += q;
                    } else {
                        float3 f = (r2 > 0.0f) ? (dv * dx) : float3(NAN);
                        if (q_spill_pair(f, o + 2u, sh_atom[m], f_acc, nonfinite_flag)) {
                            nan_bits |= 4u;
                        }
                    }
                }
            }
            int sx = simd_sum(qtot.x), sy = simd_sum(qtot.y), sz = simd_sum(qtot.z);
            if (lane == 0u) {
                sh_qx[m] = sx;
                sh_qy[m] = sy;
                sh_qz[m] = sz;
            }
        }
        uint wbase = uint(sg_id) * 96u + uint(lane) * 3u;
        sh_wo[wbase + 0u] = ao.x;  sh_wo[wbase + 1u] = ao.y;  sh_wo[wbase + 2u] = ao.z;
        sh_wh1[wbase + 0u] = ah1.x; sh_wh1[wbase + 1u] = ah1.y; sh_wh1[wbase + 2u] = ah1.z;
        sh_wh2[wbase + 0u] = ah2.x; sh_wh2[wbase + 1u] = ah2.y; sh_wh2[wbase + 2u] = ah2.z;
        sh_wnan[uint(sg_id) * 32u + uint(lane)] = nan_bits;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid < tn) {
            uint m = (ltid + tg_id) % tn;
            long3 tot = long3(sh_qx[m], sh_qy[m], sh_qz[m]) << 18;
            q_f_acc_add3(q_f_acc, sh_qidx[m], -tot);
        }
        if (active && sg_id < 3u) {
            bool first_tile = (k0 == 0u);
            uint nmask = sh_wnan[uint(lane)] | sh_wnan[32u + uint(lane)]
                       | sh_wnan[64u + uint(lane)] | sh_wnan[96u + uint(lane)];
            uint l3 = uint(lane) * 3u;
            if (sg_id == 0u) {
                long3 tot = long3(sh_wo[l3], sh_wo[l3 + 1u], sh_wo[l3 + 2u])
                          + long3(sh_wo[96u + l3], sh_wo[97u + l3], sh_wo[98u + l3])
                          + long3(sh_wo[192u + l3], sh_wo[193u + l3], sh_wo[194u + l3])
                          + long3(sh_wo[288u + l3], sh_wo[289u + l3], sh_wo[290u + l3]);
                q_flush_long_s17(q_out, o, tot, first_tile, (nmask & 1u) != 0u);
            } else if (sg_id == 1u) {
                long3 tot = long3(sh_wh1[l3], sh_wh1[l3 + 1u], sh_wh1[l3 + 2u])
                          + long3(sh_wh1[96u + l3], sh_wh1[97u + l3], sh_wh1[98u + l3])
                          + long3(sh_wh1[192u + l3], sh_wh1[193u + l3], sh_wh1[194u + l3])
                          + long3(sh_wh1[288u + l3], sh_wh1[289u + l3], sh_wh1[290u + l3]);
                q_flush_long_s17(q_out, o + 1u, tot, first_tile, (nmask & 2u) != 0u);
            } else {
                long3 tot = long3(sh_wh2[l3], sh_wh2[l3 + 1u], sh_wh2[l3 + 2u])
                          + long3(sh_wh2[96u + l3], sh_wh2[97u + l3], sh_wh2[98u + l3])
                          + long3(sh_wh2[192u + l3], sh_wh2[193u + l3], sh_wh2[194u + l3])
                          + long3(sh_wh2[288u + l3], sh_wh2[289u + l3], sh_wh2[290u + l3]);
                q_flush_long_s17(q_out, o + 2u, tot, first_tile, (nmask & 4u) != 0u);
            }
        }
        if (k0 + 128u < qu.n_qw_q) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
