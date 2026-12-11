
#include <metal_stdlib>
using namespace metal;

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

// Flattened by active (Q atom, state) so inner loops have no per-state array
// indexing or dynamic state branches and stay register-light.
struct QpQState {
    uint atom;
    uint lj_row;
    float q;
    float lam;
    float qf;
    float sigma_qi;
    uint pad0;
    uint pad1;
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

struct QwQState {
    uint atom;
    uint h_has_lj;
    float lam;
    uint pad0;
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
    uint pad1;
    uint pad2;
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
    uint pad2;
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

// Shared Q-solute pair force evaluation (exact antisymmetry between partner and Q passes).
static inline float3 qp_pair_force(float3 hj, float qj, float qj_abs, uint ctyp,
                                   float3 hi, float qq_q, float lam, float qf,
                                   float sigma_qi, const device QpLj *lj_row,
                                   const device QpSoft *soft_row) {
    float3 dx = hj - hi;
    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
    if (!(r2 > 0.0f)) {
        return float3(NAN);
    }
    float ir = rsqrt(r2);
    float ir2 = ir * ir;
    QpLj l = lj_row[ctyp];
    float dv_lj = 0.0f;
    if (l.c12 != 0.0f || l.c6 != 0.0f) {
        if (r2 < l.rlj2) {
            QpSoft sf = soft_row[ctyp];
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
    return ((dv_lj + dv_el) * lam) * dx;
}

// Gapsys Q-solute partner forces: 128-thread TG cooperatively tiles 64 Q-states
// + Q-atom positions in threadgroup memory, eliminating 128x redundant device reads;
// overwrites `q_out[partner]`.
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

    uint tid = tg_id * 128u + ltid;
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
                uint base = qa.lj_row * qu.n_qp_types;
                sum3(gh, gl, qp_pair_force(hj, qj, qj_abs, ctyp,
                                           sh_hi[m], qa.q, qa.lam,
                                           qa.qf, qa.sigma_qi, qp_lj + base, qp_soft + base));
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

// Gapsys Q-solute Q-atom forces: 128 threads (4 SIMD groups) per active Q-state `k`,
// lanes stride over `partners` and reduce deterministically into `qp_part[k]`.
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
    threadgroup float3 sh_gh[4u];
    threadgroup float3 sh_gl[4u];
    if (k >= qu.n_qp_q) {
        return;
    }
    QpQState qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    const device QpLj *lj_row = qp_lj + qa.lj_row * qu.n_qp_types;
    const device QpSoft *soft_row = qp_soft + qa.lj_row * qu.n_qp_types;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    for (uint j = ltid; j < qu.n_qp_partners; j += 128u) {
        QpPartner pt = partners[j];
        float4 aj0 = atoms_f4[pt.atom];
        sum3(gh, gl, -qp_pair_force(aj0.xyz, aj0.w, pt.qj_abs, pt.ctyp,
                                    hi, qa.q, qa.lam, qa.qf, qa.sigma_qi, lj_row, soft_row));
    }
    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 4u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qp_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Gapsys Q-water partner forces: 128-thread TG cooperatively tiles 32 Q-states
// + Q-atom positions in threadgroup memory; O atoms packed into the first
// `n_qw_o_sg` TGs and H1/H2 atoms into the remaining TGs (uniform `is_o` per TG).
kernel void qw_forces_gapsys(const device float4 *atoms_f4 [[buffer(0)]],
                             const device QwQState *qstates [[buffer(1)]],
                             const device QpLj *qw_h_lj [[buffer(2)]],
                             const device QpSoft *qw_h_soft [[buffer(3)]],
                             const device uint *qw_atoms [[buffer(4)]],
                             device float *q_out [[buffer(5)]],
                             constant QUniforms &qu [[buffer(6)]],
                             uint tg_id [[threadgroup_position_in_grid]],
                             uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup QwQState sh_qs[32u];
    threadgroup float4 sh_hq[64u];
    threadgroup float sh_lam[64u];
    threadgroup float3 sh_hi[64u];

    uint tid = tg_id * 128u + ltid;
    uint watom = qw_atoms[tid];
    bool active = watom != 0xffffffffu;
    bool is_o = tg_id < qu.n_qw_o_sg;
    float3 hj = active ? atoms_f4[watom].xyz : float3(0.0f);
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (is_o) {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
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
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_lj = gapsys_lj_dv(r2, ir2, ir,
                                                   qa.o_c12, qa.o_c6, qa.o_rlj2, qa.o_inv_rlj,
                                                   qa.o_k_rep, qa.o_k_att);
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir,
                                                       qa.o_qq, qa.o_rq2, qa.o_inv_rq, qa.o_k_el);
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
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
                sh_lam[ltid] = qa.lam;
                sh_hi[ltid] = atoms_f4[qa.atom].xyz;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (uint m = 0u; m < tile_n; m++) {
                    float4 hq = sh_hq[m];
                    float3 dx = hj - sh_hi[m];
                    float r2 = dx.x * dx.x + dx.y * dx.y + dx.z * dx.z;
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
                    } else {
                        float ir = rsqrt(r2);
                        float ir2 = ir * ir;
                        float dv_el = gapsys_el_dv_pre(r2, ir2, ir, hq.x, hq.y, hq.z, hq.w);
                        sum3(gh, gl, (dv_el * sh_lam[m]) * dx);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k0 = 0u; k0 < qu.n_qw_q; k0 += 32u) {
            uint tile_n = min(32u, qu.n_qw_q - k0);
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
                    if (!(r2 > 0.0f)) {
                        gh = float3(NAN);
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
                        sum3(gh, gl, ((dv_lj + dv_el) * qa.lam) * dx);
                    }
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

// Gapsys Q-water Q-atom forces: 256 threads (8 SIMD groups) per active Q-state `k`,
// lanes stride over water oxygens `o = qw_atoms[i]` and evaluate O, H1 (`o+1`), H2 (`o+2`)
// together for contiguous cache-line access, then reduce deterministically into `qw_part[k]`.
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
    threadgroup float3 sh_gh[8u];
    threadgroup float3 sh_gl[8u];
    if (k >= qu.n_qw_q) {
        return;
    }
    const device QwQState &qa = qstates[k];
    float3 hi = atoms_f4[qa.atom].xyz;
    float lam = qa.lam;
    float o_c12 = qa.o_c12, o_c6 = qa.o_c6, o_rlj2 = qa.o_rlj2, o_inv_rlj = qa.o_inv_rlj;
    float o_k_rep = qa.o_k_rep, o_k_att = qa.o_k_att;
    float o_qq = qa.o_qq, o_rq2 = qa.o_rq2, o_inv_rq = qa.o_inv_rq, o_k_el = qa.o_k_el;
    float h_qq = qa.h_qq, h_rq2 = qa.h_rq2, h_inv_rq = qa.h_inv_rq, h_k_el = qa.h_k_el;
    uint h_has_lj = qa.h_has_lj;
    float3 gh = float3(0.0f), gl = float3(0.0f);

    if (h_has_lj == 0u) {
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            float3 dxo = atoms_f4[o].xyz - hi;
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            if (!(r2o > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2o);
                float ir2 = ir * ir;
                float dv_lj = gapsys_lj_dv(r2o, ir2, ir, o_c12, o_c6, o_rlj2, o_inv_rlj,
                                           o_k_rep, o_k_att);
                float dv_el = gapsys_el_dv_pre(r2o, ir2, ir, o_qq, o_rq2, o_inv_rq, o_k_el);
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                float3 dxh = atoms_f4[o + s].xyz - hi;
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                if (!(r2h > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2h);
                    float ir2 = ir * ir;
                    float dv_el = gapsys_el_dv_pre(r2h, ir2, ir, h_qq, h_rq2, h_inv_rq, h_k_el);
                    sum3(gh, gl, -(dv_el * lam) * dxh);
                }
            }
        }
    } else {
        QpLj hl = qw_h_lj[k];
        QpSoft hs = qw_h_soft[k];
        for (uint i = ltid; i < qu.n_qw_waters; i += 256u) {
            uint o = qw_atoms[i];
            float3 dxo = atoms_f4[o].xyz - hi;
            float r2o = dxo.x * dxo.x + dxo.y * dxo.y + dxo.z * dxo.z;
            if (!(r2o > 0.0f)) {
                gh = float3(NAN);
            } else {
                float ir = rsqrt(r2o);
                float ir2 = ir * ir;
                float dv_lj = gapsys_lj_dv(r2o, ir2, ir, o_c12, o_c6, o_rlj2, o_inv_rlj,
                                           o_k_rep, o_k_att);
                float dv_el = gapsys_el_dv_pre(r2o, ir2, ir, o_qq, o_rq2, o_inv_rq, o_k_el);
                sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxo);
            }
            for (uint s = 1u; s <= 2u; s++) {
                float3 dxh = atoms_f4[o + s].xyz - hi;
                float r2h = dxh.x * dxh.x + dxh.y * dxh.y + dxh.z * dxh.z;
                if (!(r2h > 0.0f)) {
                    gh = float3(NAN);
                } else {
                    float ir = rsqrt(r2h);
                    float ir2 = ir * ir;
                    float dv_el = gapsys_el_dv_pre(r2h, ir2, ir, h_qq, h_rq2, h_inv_rq, h_k_el);
                    float dv_lj = gapsys_lj_dv(r2h, ir2, ir, hl.c12, hl.c6, hl.rlj2, hl.inv_rlj,
                                               hs.k_rep, hs.k_att);
                    sum3(gh, gl, -((dv_lj + dv_el) * lam) * dxh);
                }
            }
        }
    }

    simd_reduce3_hl(gh, gl, simd_w);
    if (lane == 0u) {
        sh_gh[simd_id] = gh;
        sh_gl[simd_id] = gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ltid == 0u) {
        float3 th = sh_gh[0], tl = sh_gl[0];
        for (uint s = 1u; s < 8u; s++) {
            sum3(th, tl, sh_gh[s]);
            tl += sh_gl[s];
        }
        device float *dst = qw_part + 8u * k;
        dst[0] = th.x; dst[1] = th.y; dst[2] = th.z;
        dst[3] = tl.x; dst[4] = tl.y; dst[5] = tl.z;
        dst[6] = 0.0f; dst[7] = 0.0f;
    }
}

// Phase 2 Q-atom reduction: reduces `qp_part` and `qw_part` into Q-atom slots
// of `q_out` with compensated f32 two-sum, leaving non-Q partner/water slots
// untouched.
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
    if (qs.x != 0xffffffffu && qu.n_qp_partners > 0u) {
        const device float *p = qp_part + 8u * qs.x;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.y != 0xffffffffu && qu.n_qp_partners > 0u) {
        const device float *p = qp_part + 8u * qs.y;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.z != 0xffffffffu && qu.n_qw_waters > 0u) {
        const device float *p = qw_part + 8u * qs.z;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    if (qs.w != 0xffffffffu && qu.n_qw_waters > 0u) {
        const device float *p = qw_part + 8u * qs.w;
        sum3(qgh, qgl, float3(p[0], p[1], p[2]));
        qgl += float3(p[3], p[4], p[5]);
    }
    device float *qr = q_out + 8u * atom;
    qr[0] = qgh.x; qr[1] = qgh.y; qr[2] = qgh.z;
    qr[3] = qgl.x; qr[4] = qgl.y; qr[5] = qgl.z;
    qr[6] = 0.0f;  qr[7] = 0.0f;
}
