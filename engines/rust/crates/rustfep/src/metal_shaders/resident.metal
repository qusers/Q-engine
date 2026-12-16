
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

struct Atom {
    packed_float3 hi;
    float q;
    packed_float3 lo;
    uint typ;
};

struct GpuShell {
    float rout;
    float dr;
    float cstb;
    float avtheta;
    float avn_insh;
    float theta_corr;
    uint n_insh;
    float energy;
};

struct AtomMeta {
    float winv;
    float mass_hi;
    float mass_lo;
    uint group_flags;
};

struct GpuThermoState {
    float tscale_solute_hi;
    float tscale_solute_lo;
    float tscale_solvent_hi;
    float tscale_solvent_lo;
    float tscale_excl_hi;
    float tscale_excl_lo;
    float last_tfree_hi;
    float last_tfree_lo;
    float r_eff_hi;
    float r_eff_lo;
    uint pad0;
    uint pad1;
};

struct IntegratorUniforms {
    uint natom;
    uint nat_solute;
    uint n_tg;
    uint has_constraints;
    uint split_excl;
    uint separate_scaling;
    uint detail_temps;
    uint excl_thermo_separate;
    uint has_excl_dof;
    uint has_fk_wsphere;
    uint bonded_active;
    uint bonded_num_tg;
    uint combine_num_tg;
    uint wpol_active;
    uint nsh;
    uint pack_solute;
    float dt_hi;
    float dt_lo;
    float ratio_hi;
    float ratio_lo;
    float temp0_hi;
    float temp0_lo;
    float ekinmax_hi;
    float ekinmax_lo;
    float rwat_hi;
    float rwat_lo;
    float fk_wsphere_hi;
    float fk_wsphere_lo;
    float boltz;
    float ndegf;
    float ndegfree;
    float ndegfree_solute;
    float ndegfree_solvent;
    float ndeg_excl;
    float inv_dt_hi;
    float inv_dt_lo;
    uint origin_bits_lo[3];
    uint origin_bits_hi[3];
    uint pad_origin[2];
};

struct StepIntUniform {
    uint step_idx;
    int obs_slot;
    int trj_slot;
    uint want_grms;
    uint pad[60];
};

struct GpuStepTemp {
    float temp_hi;
    float temp_lo;
    float tfree_hi;
    float tfree_lo;
    float tfree_solute_hi;
    float tfree_solute_lo;
    float tfree_solvent_hi;
    float tfree_solvent_lo;
    float kinetic_hi;
    float kinetic_lo;
    float kinetic_free_hi;
    float kinetic_free_lo;
    float texcl_hi;
    float texcl_lo;
    float tscale_solute_hi;
    float tscale_solute_lo;
    float tscale_solvent_hi;
    float tscale_solvent_lo;
    float grms_sq_hi;
    float grms_sq_lo;
};

struct GpuObsEnergies {
    float hi[16];
    float lo[16];
};

struct GpuLincsComp {
    uint atom_offset;
    uint n_atoms;
    uint constr_offset;
    uint n_constr;
    uint coup_offset;
    uint n_couplings;
};

struct GpuLincsAtom {
    uint global_atom;
    float inv_m_hi;
    float inv_m_lo;
    uint pad;
};

struct GpuLincsConstr {
    uint local_i;
    uint local_j;
    uint coup_start;
    uint coup_end;
    float target_hi;
    float target_lo;
    float scale_hi;
    float scale_lo;
};

struct GpuLincsCoup {
    uint col_local;
    uint pad;
    float pre_hi;
    float pre_lo;
};

struct LincsUniforms {
    uint n_comps;
    uint n_single;
    uint n_star2;
    uint n_star3;
    uint expansion_order;
    uint rotations;
    uint max_rotations;
    uint pad0;
    float tol_hi;
    float tol_lo;
    float fatal_hi;
    float fatal_lo;
};

struct SettleUniforms {
    uint n_waters;
    uint pad0;
    float mass_o_hi;
    float mass_o_lo;
    float mass_h_hi;
    float mass_h_lo;
    float inv_total_mass_hi;
    float inv_total_mass_lo;
    float ra_hi;
    float ra_lo;
    float rb_hi;
    float rb_lo;
    float rc_hi;
    float rc_lo;
    float d_hh_hi;
    float d_hh_lo;
};

// Double-single (~48-bit) IEEE-754 helpers.
struct Ds {
    float hi;
    float lo;
};

struct Ds3 {
    Ds x;
    Ds y;
    Ds z;
};

static inline Ds two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return Ds{s, e};
}

static inline Ds ds_add(Ds a, Ds b) {
    Ds s = two_sum(a.hi, b.hi);
    return two_sum(s.hi, s.lo + (a.lo + b.lo));
}

// Full 20-op Dekker/Shewchuk addition matching `full.metal::ds_add` bit-for-bit,
// used by `leap_frog_save` so observed steps match `combine_and_leap_grad` in bits.
static inline Ds ds_add_exact(Ds a, Ds b) {
    Ds s = two_sum(a.hi, b.hi);
    Ds t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return two_sum(s.hi, s.lo);
}

static inline Ds ds_sub_exact(Ds a, Ds b) {
    return ds_add_exact(a, Ds{-b.hi, -b.lo});
}

static inline Ds ds_neg(Ds a) {
    return Ds{-a.hi, -a.lo};
}

static inline Ds ds_sub(Ds a, Ds b) {
    return ds_add(a, Ds{-b.hi, -b.lo});
}

static inline Ds two_prod(float a, float b) {
    float p = a * b;
    float err = fma(a, b, -p);
    return Ds{p, err};
}

static inline Ds ds_mul(Ds a, Ds b) {
    Ds p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_sqr(Ds a) {
    Ds p = two_prod(a.hi, a.hi);
    p.lo += 2.0f * a.hi * a.lo;
    return two_sum(p.hi, p.lo);
}

static inline Ds ds_div(Ds a, Ds b) {
    float inv_b = 1.0f / b.hi;
    float q1 = a.hi * inv_b;
    Ds r = ds_sub(a, ds_mul(b, Ds{q1, 0.0f}));
    float q2 = r.hi * inv_b;
    r = ds_sub(r, ds_mul(b, Ds{q2, 0.0f}));
    float q3 = r.hi * inv_b;
    Ds s = two_sum(q1, q2);
    return ds_add(s, Ds{q3, 0.0f});
}

static inline bool ds_isfinite(Ds a) {
    return isfinite(a.hi) && isfinite(a.lo);
}

static inline bool ds3_isfinite(Ds3 v) {
    return ds_isfinite(v.x) && ds_isfinite(v.y) && ds_isfinite(v.z);
}

static inline Ds ds_sqrt(Ds a) {
    a = two_sum(a.hi, a.lo);
    if (a.hi <= 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    float x0 = sqrt(a.hi);
    Ds r1 = ds_sub(a, two_prod(x0, x0));
    float dx = r1.hi / (2.0f * x0);
    return two_sum(x0, dx);
}

static inline Ds ds_rsqrt(Ds a) {
    a = two_sum(a.hi, a.lo);
    if (a.hi <= 0.0f) {
        return Ds{0.0f, 0.0f};
    }
    float y0 = 1.0f / sqrt(a.hi);
    Ds r = ds_sub(Ds{1.0f, 0.0f}, ds_mul(a, two_prod(y0, y0)));
    float dy = 0.5f * y0 * r.hi;
    return two_sum(y0, dy);
}

static inline Ds ds_abs(Ds a) {
    Ds n = two_sum(a.hi, a.lo);
    return (n.hi < 0.0f || (n.hi == 0.0f && n.lo < 0.0f)) ? Ds{-n.hi, -n.lo} : n;
}

static inline bool ds_lt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi < 0.0f || (d.hi == 0.0f && d.lo < 0.0f);
}

static inline bool ds_le(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi < 0.0f || (d.hi == 0.0f && d.lo <= 0.0f);
}

static inline bool ds_gt(Ds a, Ds b) {
    Ds d = ds_sub(a, b);
    return d.hi > 0.0f || (d.hi == 0.0f && d.lo > 0.0f);
}

static inline Ds ds_max_zero(Ds a) {
    Ds n = two_sum(a.hi, a.lo);
    if (n.hi < 0.0f || (n.hi == 0.0f && n.lo < 0.0f)) {
        return Ds{0.0f, 0.0f};
    }
    return n;
}

static inline Ds ds_clamp_unit(Ds v) {
    Ds one = Ds{1.0f, 0.0f};
    Ds neg_one = Ds{-1.0f, 0.0f};
    if (ds_gt(v, one)) {
        return one;
    }
    if (ds_lt(v, neg_one)) {
        return neg_one;
    }
    return v;
}

static inline Ds3 ds3_add(Ds3 a, Ds3 b) {
    return Ds3{ds_add(a.x, b.x), ds_add(a.y, b.y), ds_add(a.z, b.z)};
}

static inline Ds3 ds3_sub(Ds3 a, Ds3 b) {
    return Ds3{ds_sub(a.x, b.x), ds_sub(a.y, b.y), ds_sub(a.z, b.z)};
}

static inline Ds3 ds3_scale(Ds3 v, Ds s) {
    return Ds3{ds_mul(v.x, s), ds_mul(v.y, s), ds_mul(v.z, s)};
}

static inline Ds3 ds3_div(Ds3 v, Ds s) {
    return Ds3{ds_div(v.x, s), ds_div(v.y, s), ds_div(v.z, s)};
}

static inline Ds ds3_dot(Ds3 a, Ds3 b) {
    return ds_add(ds_add(ds_mul(a.x, b.x), ds_mul(a.y, b.y)), ds_mul(a.z, b.z));
}

static inline Ds3 ds3_cross(Ds3 a, Ds3 b) {
    return Ds3{
        ds_sub(ds_mul(a.y, b.z), ds_mul(a.z, b.y)),
        ds_sub(ds_mul(a.z, b.x), ds_mul(a.x, b.z)),
        ds_sub(ds_mul(a.x, b.y), ds_mul(a.y, b.x))
    };
}

static inline Ds3 load_atom_ds3(const device Atom *atoms, uint i) {
    Atom a = atoms[i];
    float3 h = float3(a.hi);
    float3 l = float3(a.lo);
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

static inline Ds3 load_f4_ds3(const device float4 *hi_buf, const device float4 *lo_buf, uint i) {
    float4 h = hi_buf[i];
    float4 l = lo_buf[i];
    return Ds3{Ds{h.x, l.x}, Ds{h.y, l.y}, Ds{h.z, l.z}};
}

// Phase 4 (concurrent with `leap_frog_save` on observed steps): reduces GPU
// non-Q threadgroup energy tables and `wpol_shells` into `snap_energies[obs_slot]`.
kernel void reduce_obs_energies(const device float *combine_tg [[buffer(0)]],
                                const device float *bonded_tg [[buffer(1)]],
                                const device GpuShell *wpol_shells [[buffer(2)]],
                                device GpuObsEnergies *snap_energies [[buffer(3)]],
                                device atomic_uint *batch_error_flag [[buffer(4)]],
                                constant IntegratorUniforms &iu [[buffer(5)]],
                                constant StepIntUniform &su [[buffer(6)]],
                                uint ltid [[thread_index_in_threadgroup]]) {
    if (su.obs_slot < 0 || ltid >= 16u) {
        return;
    }
    uint slot = uint(su.obs_slot);
    Ds acc = Ds{0.0f, 0.0f};
    if (ltid < 10u) {
        for (uint tg = 0u; tg < iu.combine_num_tg; tg++) {
            const device float *r = combine_tg + 20u * tg;
            Ds v = two_sum(r[ltid], r[10u + ltid]);
            acc = ds_add(acc, v);
        }
        if (ltid < 6u) {
            acc = ds_mul(acc, Ds{0.5f, 0.0f});
        }
    } else if (ltid < 14u) {
        if (iu.bonded_active != 0u) {
            uint c = ltid - 10u;
            for (uint tg = 0u; tg < iu.bonded_num_tg; tg++) {
                const device float *r = bonded_tg + 8u * tg;
                Ds v = two_sum(r[c], r[4u + c]);
                acc = ds_add(acc, v);
            }
        }
    } else if (ltid == 14u) {
        if (iu.wpol_active != 0u) {
            for (uint is = 0u; is < iu.nsh; is++) {
                acc = ds_add(acc, Ds{wpol_shells[is].energy, 0.0f});
            }
        }
    }
    if (!ds_isfinite(acc)) {
        atomic_fetch_or_explicit(batch_error_flag, 1u, memory_order_relaxed);
    }
    snap_energies[slot].hi[ltid] = acc.hi;
    snap_energies[slot].lo[ltid] = acc.lo;
}

// Phase 4: saves `x_old` (and optional pre-integration `snap_x[obs_slot]`),
// optional `grms` partial sum, and performs double-single leap-frog update.
kernel void leap_frog_save(device Atom *atoms [[buffer(0)]],
                           device float4 *x_old_hi [[buffer(1)]],
                           device float4 *x_old_lo [[buffer(2)]],
                           device float4 *v_hi [[buffer(3)]],
                           device float4 *v_lo [[buffer(4)]],
                           const device float *f_tot [[buffer(5)]],
                           const device AtomMeta *atom_meta [[buffer(6)]],
                           const device GpuThermoState *thermo [[buffer(7)]],
                           device float4 *snap_x_hi [[buffer(8)]],
                           device float4 *snap_x_lo [[buffer(9)]],
                           device float2 *grms_tg [[buffer(10)]],
                           constant IntegratorUniforms &iu [[buffer(11)]],
                           constant StepIntUniform &su [[buffer(12)]],
                           uint tg_id [[threadgroup_position_in_grid]],
                           uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_gh[256u];
    threadgroup float sh_gl[256u];

    uint i = tg_id * 256u + ltid;
    Ds f_sq = Ds{0.0f, 0.0f};
    if (i < iu.natom) {
        Atom a = atoms[i];
        float3 xh = float3(a.hi);
        float3 xl = float3(a.lo);
        x_old_hi[i] = float4(xh, 0.0f);
        x_old_lo[i] = float4(xl, 0.0f);
        if (su.obs_slot >= 0) {
            uint base = uint(su.obs_slot) * iu.natom + i;
            snap_x_hi[base] = float4(xh, 0.0f);
            snap_x_lo[base] = float4(xl, 0.0f);
        }
        const device float *fp = f_tot + 8u * i;
        Ds fx = two_sum(fp[0], fp[3]);
        Ds fy = two_sum(fp[1], fp[4]);
        Ds fz = two_sum(fp[2], fp[5]);
        if (su.want_grms != 0u) {
            f_sq = ds_add(ds_add(ds_sqr(fx), ds_sqr(fy)), ds_sqr(fz));
        }
        AtomMeta m = atom_meta[i];
        GpuThermoState th = thermo[0];
        bool is_solvent = (m.group_flags & 1u) != 0u;
        bool is_excl = (m.group_flags & 2u) != 0u;
        Ds ts;
        if (iu.split_excl != 0u && is_excl) {
            ts = Ds{th.tscale_excl_hi, th.tscale_excl_lo};
        } else if (is_solvent) {
            ts = Ds{th.tscale_solvent_hi, th.tscale_solvent_lo};
        } else {
            ts = Ds{th.tscale_solute_hi, th.tscale_solute_lo};
        }
        Ds dt = Ds{iu.dt_hi, iu.dt_lo};
        Ds w_dt = ds_mul(Ds{m.winv, 0.0f}, dt);
        float4 vh4 = v_hi[i];
        float4 vl4 = v_lo[i];
        Ds vx = ds_mul(ds_sub_exact(Ds{vh4.x, vl4.x}, ds_mul(fx, w_dt)), ts);
        Ds vy = ds_mul(ds_sub_exact(Ds{vh4.y, vl4.y}, ds_mul(fy, w_dt)), ts);
        Ds vz = ds_mul(ds_sub_exact(Ds{vh4.z, vl4.z}, ds_mul(fz, w_dt)), ts);
        Ds nx = ds_add_exact(Ds{xh.x, xl.x}, ds_mul(vx, dt));
        Ds ny = ds_add_exact(Ds{xh.y, xl.y}, ds_mul(vy, dt));
        Ds nz = ds_add_exact(Ds{xh.z, xl.z}, ds_mul(vz, dt));
        atoms[i].hi = packed_float3(nx.hi, ny.hi, nz.hi);
        atoms[i].lo = packed_float3(nx.lo, ny.lo, nz.lo);
        v_hi[i] = float4(vx.hi, vy.hi, vz.hi, 0.0f);
        v_lo[i] = float4(vx.lo, vy.lo, vz.lo, 0.0f);
    }
    if (su.want_grms != 0u) {
        sh_gh[ltid] = f_sq.hi;
        sh_gl[ltid] = f_sq.lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) {
            Ds acc = Ds{0.0f, 0.0f};
            for (uint k = 0u; k < 256u; k++) {
                acc = ds_add(acc, Ds{sh_gh[k], sh_gl[k]});
            }
            grms_tg[tg_id] = float2(acc.hi, acc.lo);
        }
    }
}

static inline void lincs_solve_expansion(thread Ds *rhs_a,
                                         thread Ds *rhs_b,
                                         thread Ds *sol,
                                         const thread Ds *coup,
                                         const device GpuLincsConstr *constrs,
                                         const device GpuLincsCoup *coups,
                                         uint c_off,
                                         uint n_constr,
                                         uint coup_off,
                                         uint n_couplings,
                                         uint expansion_order) {
    for (uint k = 0u; k < n_constr; k++) {
        sol[k] = rhs_a[k];
    }
    if (n_couplings == 0u) {
        return;
    }
    for (uint order = 1u; order <= expansion_order; order++) {
        if ((order & 1u) == 1u) {
            for (uint row = 0u; row < n_constr; row++) {
                GpuLincsConstr c = constrs[c_off + row];
                Ds val = Ds{0.0f, 0.0f};
                for (uint p = c.coup_start; p < c.coup_end; p++) {
                    val = ds_add(val, ds_mul(coup[p - coup_off], rhs_a[coups[p].col_local]));
                }
                rhs_b[row] = val;
                sol[row] = ds_add(sol[row], val);
            }
        } else {
            for (uint row = 0u; row < n_constr; row++) {
                GpuLincsConstr c = constrs[c_off + row];
                Ds val = Ds{0.0f, 0.0f};
                for (uint p = c.coup_start; p < c.coup_end; p++) {
                    val = ds_add(val, ds_mul(coup[p - coup_off], rhs_b[coups[p].col_local]));
                }
                rhs_a[row] = val;
                sol[row] = ds_add(sol[row], val);
            }
        }
    }
}

static inline void lincs_apply_solution(thread Ds3 *x_new,
                                        const thread Ds *inv_m,
                                        const thread Ds3 *dir,
                                        const thread Ds *sol,
                                        const device GpuLincsConstr *constrs,
                                        uint c_off,
                                        uint n_constr) {
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds sf = ds_mul(Ds{c.scale_hi, c.scale_lo}, sol[k]);
        Ds3 corr = ds3_scale(dir[k], sf);
        x_new[c.local_i] = ds3_sub(x_new[c.local_i], ds3_scale(corr, inv_m[c.local_i]));
        x_new[c.local_j] = ds3_add(x_new[c.local_j], ds3_scale(corr, inv_m[c.local_j]));
    }
}

static inline bool lincs_within_tol(const thread Ds3 *x_new,
                                    const device GpuLincsConstr *constrs,
                                    uint c_off,
                                    uint n_constr,
                                    Ds tol,
                                    thread bool &within) {
    within = true;
    Ds zero = Ds{0.0f, 0.0f};
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
        Ds l2 = ds3_dot(b, b);
        if (!ds_isfinite(l2) || ds_lt(l2, zero)) {
            return false;
        }
        Ds len = ds_sqrt(l2);
        Ds target = Ds{c.target_hi, c.target_lo};
        Ds diff = ds_abs(ds_sub(len, target));
        if (!ds_isfinite(diff)) {
            return false;
        }
        if (ds_gt(diff, ds_mul(tol, target))) {
            within = false;
        }
    }
    return true;
}

// Phase 5a: LINCS connected-component constraint solver in double-single precision.
// Templated by max component bounds so small H-bond clusters (<= 3 bonds, <= 4 atoms,
// <= 6 couplings) stay register-resident without spilling 1.8 KB/thread to device memory.
template <uint MAX_A, uint MAX_C, uint MAX_P>
static inline void lincs_solve_component(device Atom *atoms,
                                         const device float4 *x_old_hi,
                                         const device float4 *x_old_lo,
                                         const device GpuLincsComp *comps,
                                         const device GpuLincsAtom *comp_atoms,
                                         const device GpuLincsConstr *constrs,
                                         const device GpuLincsCoup *coups,
                                         device atomic_uint *batch_error_flag,
                                         constant LincsUniforms &lu,
                                         uint cid) {
    if (cid >= lu.n_comps) {
        return;
    }
    GpuLincsComp comp = comps[cid];
    uint a_off = comp.atom_offset;
    uint n_atoms = comp.n_atoms;
    uint c_off = comp.constr_offset;
    uint n_constr = comp.n_constr;
    uint coup_off = comp.coup_offset;
    uint n_couplings = comp.n_couplings;
    if (n_constr == 0u || n_constr > MAX_C || n_atoms > MAX_A || n_couplings > MAX_P) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }

    Ds3 x_new[MAX_A];
    Ds inv_m[MAX_A];
    Ds3 dir[MAX_C];
    Ds coup[MAX_P];
    Ds rhs_a[MAX_C];
    Ds rhs_b[MAX_C];
    Ds sol[MAX_C];

    for (uint a = 0u; a < n_atoms; a++) {
        GpuLincsAtom la = comp_atoms[a_off + a];
        x_new[a] = load_atom_ds3(atoms, la.global_atom);
        inv_m[a] = Ds{la.inv_m_hi, la.inv_m_lo};
    }

    // 1. Linear step: bond directions from x_old, coupling matrix, Neumann solve.
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        uint gi = comp_atoms[a_off + c.local_i].global_atom;
        uint gj = comp_atoms[a_off + c.local_j].global_atom;
        Ds3 oi = load_f4_ds3(x_old_hi, x_old_lo, gi);
        Ds3 oj = load_f4_ds3(x_old_hi, x_old_lo, gj);
        Ds3 b = ds3_sub(oi, oj);
        Ds l2 = ds3_dot(b, b);
        if (!ds_isfinite(l2) || ds_le(l2, min_pos)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds inv_s = ds_rsqrt(l2);
        dir[k] = ds3_scale(b, inv_s);
    }
    for (uint row = 0u; row < n_constr; row++) {
        GpuLincsConstr c = constrs[c_off + row];
        for (uint p = c.coup_start; p < c.coup_end; p++) {
            GpuLincsCoup cp = coups[p];
            Ds val = ds_mul(Ds{cp.pre_hi, cp.pre_lo}, ds3_dot(dir[row], dir[cp.col_local]));
            if (!ds_isfinite(val)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            coup[p - coup_off] = val;
        }
    }
    for (uint k = 0u; k < n_constr; k++) {
        GpuLincsConstr c = constrs[c_off + k];
        Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
        Ds proj = ds3_dot(dir[k], b);
        Ds r = ds_mul(Ds{c.scale_hi, c.scale_lo}, ds_sub(proj, Ds{c.target_hi, c.target_lo}));
        if (!ds_isfinite(r)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        rhs_a[k] = r;
    }
    lincs_solve_expansion(rhs_a, rhs_b, sol, coup, constrs, coups,
                          c_off, n_constr, coup_off, n_couplings, lu.expansion_order);
    for (uint k = 0u; k < n_constr; k++) {
        if (!ds_isfinite(sol[k])) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
    }
    lincs_apply_solution(x_new, inv_m, dir, sol, constrs, c_off, n_constr);

    // 2. Nonlinear rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        for (uint k = 0u; k < n_constr; k++) {
            GpuLincsConstr c = constrs[c_off + k];
            Ds3 b = ds3_sub(x_new[c.local_i], x_new[c.local_j]);
            Ds l2 = ds3_dot(b, b);
            Ds t = Ds{c.target_hi, c.target_lo};
            Ds t2 = ds_sqr(t);
            Ds rad = ds_sub(ds_mul(two, t2), l2);
            Ds neg_lim = ds_neg(ds_mul(dom_tol, t2));
            if (!ds_isfinite(l2) || !ds_isfinite(rad) || ds_lt(rad, neg_lim)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds proj = ds_sqrt(ds_max_zero(rad));
            rhs_a[k] = ds_mul(Ds{c.scale_hi, c.scale_lo}, ds_sub(t, proj));
        }
        lincs_solve_expansion(rhs_a, rhs_b, sol, coup, constrs, coups,
                              c_off, n_constr, coup_off, n_couplings, lu.expansion_order);
        for (uint k = 0u; k < n_constr; k++) {
            if (!ds_isfinite(sol[k])) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
        }
        lincs_apply_solution(x_new, inv_m, dir, sol, constrs, c_off, n_constr);
        if (iter >= lu.rotations) {
            finite = lincs_within_tol(x_new, constrs, c_off, n_constr, tol, within);
            if (!finite) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        finite = lincs_within_tol(x_new, constrs, c_off, n_constr, final_lim, within);
    }
    if (!finite || !within) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    for (uint a = 0u; a < n_atoms; a++) {
        if (!ds3_isfinite(x_new[a])) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
    }
    for (uint a = 0u; a < n_atoms; a++) {
        uint ga = comp_atoms[a_off + a].global_atom;
        atoms[ga].hi = packed_float3(x_new[a].x.hi, x_new[a].y.hi, x_new[a].z.hi);
        atoms[ga].lo = packed_float3(x_new[a].x.lo, x_new[a].y.lo, x_new[a].z.lo);
    }
}

// Register-only bit-identical Ds LINCS solver for isolated single-bond
// components (`n_constr == 1 && n_atoms == 2 && n_couplings == 0`, e.g. N-H,
// C-H, O-H pairs), avoiding dynamically indexed stack arrays.
static inline void lincs_solve_single(device Atom *atoms,
                                      const device float4 *x_old_hi,
                                      const device float4 *x_old_lo,
                                      const device GpuLincsAtom *comp_atoms,
                                      const device GpuLincsConstr *constrs,
                                      device atomic_uint *batch_error_flag,
                                      constant LincsUniforms &lu,
                                      uint a_off,
                                      uint c_off) {
    GpuLincsConstr c = constrs[c_off];
    GpuLincsAtom lai = comp_atoms[a_off + c.local_i];
    GpuLincsAtom laj = comp_atoms[a_off + c.local_j];
    uint gi = lai.global_atom;
    uint gj = laj.global_atom;
    Ds inv_mi = Ds{lai.inv_m_hi, lai.inv_m_lo};
    Ds inv_mj = Ds{laj.inv_m_hi, laj.inv_m_lo};
    Ds3 xi = load_atom_ds3(atoms, gi);
    Ds3 xj = load_atom_ds3(atoms, gj);
    Ds3 oi = load_f4_ds3(x_old_hi, x_old_lo, gi);
    Ds3 oj = load_f4_ds3(x_old_hi, x_old_lo, gj);
    Ds3 b0 = ds3_sub(oi, oj);
    Ds l2_0 = ds3_dot(b0, b0);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    if (!ds_isfinite(l2_0) || ds_le(l2_0, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 dir = ds3_scale(b0, ds_rsqrt(l2_0));
    Ds scale = Ds{c.scale_hi, c.scale_lo};
    Ds target = Ds{c.target_hi, c.target_lo};

    // 1. Linear step.
    Ds3 b = ds3_sub(xi, xj);
    Ds proj = ds3_dot(dir, b);
    Ds sol = ds_mul(scale, ds_sub(proj, target));
    if (!ds_isfinite(sol)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds sf = ds_mul(scale, sol);
    Ds3 corr = ds3_scale(dir, sf);
    xi = ds3_sub(xi, ds3_scale(corr, inv_mi));
    xj = ds3_add(xj, ds3_scale(corr, inv_mj));

    // 2. Nonlinear rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds t2 = ds_sqr(target);
    Ds two_t2 = ds_mul(two, t2);
    Ds neg_lim = ds_neg(ds_mul(dom_tol, t2));
    Ds tol_t = ds_mul(tol, target);
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br = ds3_sub(xi, xj);
        Ds l2 = ds3_dot(br, br);
        Ds rad = ds_sub(two_t2, l2);
        if (!ds_isfinite(l2) || !ds_isfinite(rad) || ds_lt(rad, neg_lim)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds pr = ds_sqrt(ds_max_zero(rad));
        Ds rsol = ds_mul(scale, ds_sub(target, pr));
        if (!ds_isfinite(rsol)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        Ds rsf = ds_mul(scale, rsol);
        Ds3 rcorr = ds3_scale(dir, rsf);
        xi = ds3_sub(xi, ds3_scale(rcorr, inv_mi));
        xj = ds3_add(xj, ds3_scale(rcorr, inv_mj));
        if (iter >= lu.rotations) {
            Ds3 bc = ds3_sub(xi, xj);
            Ds cl2 = ds3_dot(bc, bc);
            if (!ds_isfinite(cl2) || ds_lt(cl2, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds diff = ds_abs(ds_sub(ds_sqrt(cl2), target));
            if (!ds_isfinite(diff)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(diff, tol_t);
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds3 bc = ds3_sub(xi, xj);
        Ds cl2 = ds3_dot(bc, bc);
        if (!ds_isfinite(cl2) || ds_lt(cl2, zero)) {
            finite = false;
        } else {
            Ds diff = ds_abs(ds_sub(ds_sqrt(cl2), target));
            if (!ds_isfinite(diff)) {
                finite = false;
            } else {
                within = !ds_gt(diff, ds_mul(final_lim, target));
            }
        }
    }
    if (!finite || !within || !ds3_isfinite(xi) || !ds3_isfinite(xj)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    atoms[gi].hi = packed_float3(xi.x.hi, xi.y.hi, xi.z.hi);
    atoms[gi].lo = packed_float3(xi.x.lo, xi.y.lo, xi.z.lo);
    atoms[gj].hi = packed_float3(xj.x.hi, xj.y.hi, xj.z.hi);
    atoms[gj].lo = packed_float3(xj.x.lo, xj.y.lo, xj.z.lo);
}

kernel void lincs_single_components(device Atom *atoms [[buffer(0)]],
                                    const device float4 *x_old_hi [[buffer(1)]],
                                    const device float4 *x_old_lo [[buffer(2)]],
                                    const device GpuLincsComp *comps [[buffer(3)]],
                                    const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                    const device GpuLincsConstr *constrs [[buffer(5)]],
                                    const device GpuLincsCoup *coups [[buffer(6)]],
                                    device atomic_uint *batch_error_flag [[buffer(7)]],
                                    constant LincsUniforms &lu [[buffer(8)]],
                                    uint cid [[thread_position_in_grid]]) {
    (void)coups;
    if (cid >= lu.n_single) {
        return;
    }
    GpuLincsComp comp = comps[cid];
    lincs_solve_single(atoms, x_old_hi, x_old_lo, comp_atoms, constrs,
                       batch_error_flag, lu, comp.atom_offset, comp.constr_offset);
}

// Register-only bit-identical Ds LINCS solver for canonical 2-bond star components
// (`n_atoms == 3, n_constr == 2, n_couplings == 2`, bonds `(0,1)` and `(0,2)`, e.g. CH2/NH2).
kernel void lincs_star2_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid >= lu.n_star2) {
        return;
    }
    GpuLincsComp comp = comps[lu.n_single + tid];
    uint a_off = comp.atom_offset;
    uint c_off = comp.constr_offset;
    GpuLincsAtom la0 = comp_atoms[a_off + 0u];
    GpuLincsAtom la1 = comp_atoms[a_off + 1u];
    GpuLincsAtom la2 = comp_atoms[a_off + 2u];
    uint g0 = la0.global_atom, g1 = la1.global_atom, g2 = la2.global_atom;
    Ds im0 = Ds{la0.inv_m_hi, la0.inv_m_lo};
    Ds im1 = Ds{la1.inv_m_hi, la1.inv_m_lo};
    Ds im2 = Ds{la2.inv_m_hi, la2.inv_m_lo};
    Ds3 x0 = load_atom_ds3(atoms, g0);
    Ds3 x1 = load_atom_ds3(atoms, g1);
    Ds3 x2 = load_atom_ds3(atoms, g2);
    Ds3 o0 = load_f4_ds3(x_old_hi, x_old_lo, g0);
    Ds3 o1 = load_f4_ds3(x_old_hi, x_old_lo, g1);
    Ds3 o2 = load_f4_ds3(x_old_hi, x_old_lo, g2);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    Ds3 b0 = ds3_sub(o0, o1);
    Ds3 b1 = ds3_sub(o0, o2);
    Ds l2_0 = ds3_dot(b0, b0);
    Ds l2_1 = ds3_dot(b1, b1);
    if (!ds_isfinite(l2_0) || ds_le(l2_0, min_pos) || !ds_isfinite(l2_1) || ds_le(l2_1, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d0 = ds3_scale(b0, ds_rsqrt(l2_0));
    Ds3 d1 = ds3_scale(b1, ds_rsqrt(l2_1));
    GpuLincsConstr c0 = constrs[c_off + 0u];
    GpuLincsConstr c1 = constrs[c_off + 1u];
    Ds sc0 = Ds{c0.scale_hi, c0.scale_lo}, sc1 = Ds{c1.scale_hi, c1.scale_lo};
    Ds t0 = Ds{c0.target_hi, c0.target_lo}, t1 = Ds{c1.target_hi, c1.target_lo};
    GpuLincsCoup cp01 = coups[c0.coup_start];
    GpuLincsCoup cp10 = coups[c1.coup_start];
    Ds d01 = ds3_dot(d0, d1);
    Ds a01 = ds_mul(Ds{cp01.pre_hi, cp01.pre_lo}, d01);
    Ds a10 = ds_mul(Ds{cp10.pre_hi, cp10.pre_lo}, d01);
    if (!ds_isfinite(a01) || !ds_isfinite(a10)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds one_v = Ds{1.0f, 0.0f};
    Ds det2 = ds_sub(one_v, ds_mul(a01, a10));
    bool use_direct2 = isfinite(det2.hi) && fabs(det2.hi) >= 0.1f;
    Ds inv_det2 = use_direct2 ? ds_div(one_v, det2) : one_v;
    Ds m00_2 = inv_det2;
    Ds m01_2 = ds_mul(a01, inv_det2);
    Ds m10_2 = ds_mul(a10, inv_det2);

    // 1. Linear step.
    Ds ra0 = ds_mul(sc0, ds_sub(ds3_dot(d0, ds3_sub(x0, x1)), t0));
    Ds ra1 = ds_mul(sc1, ds_sub(ds3_dot(d1, ds3_sub(x0, x2)), t1));
    if (!ds_isfinite(ra0) || !ds_isfinite(ra1)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds s0, s1;
    if (use_direct2) {
        s0 = ds_add(ds_mul(m00_2, ra0), ds_mul(m01_2, ra1));
        s1 = ds_add(ds_mul(m10_2, ra0), ds_mul(m00_2, ra1));
    } else {
        s0 = ra0; s1 = ra1;
        Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f};
        for (uint order = 1u; order <= lu.expansion_order; order++) {
            if ((order & 1u) == 1u) {
                rb0 = ds_mul(a01, ra1);
                rb1 = ds_mul(a10, ra0);
                s0 = ds_add(s0, rb0);
                s1 = ds_add(s1, rb1);
            } else {
                ra0 = ds_mul(a01, rb1);
                ra1 = ds_mul(a10, rb0);
                s0 = ds_add(s0, ra0);
                s1 = ds_add(s1, ra1);
            }
        }
    }
    if (!ds_isfinite(s0) || !ds_isfinite(s1)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds sf0 = ds_mul(sc0, s0);
    x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
    x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
    Ds sf1 = ds_mul(sc1, s1);
    x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
    x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));

    // 2. Rotational corrections.
    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds t0_2 = ds_sqr(t0), t1_2 = ds_sqr(t1);
    Ds two_t0 = ds_mul(two, t0_2), two_t1 = ds_mul(two, t1_2);
    Ds neg0 = ds_neg(ds_mul(dom_tol, t0_2)), neg1 = ds_neg(ds_mul(dom_tol, t1_2));
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br0 = ds3_sub(x0, x1);
        Ds3 br1 = ds3_sub(x0, x2);
        Ds cl0 = ds3_dot(br0, br0);
        Ds cl1 = ds3_dot(br1, br1);
        Ds rad0 = ds_sub(two_t0, cl0);
        Ds rad1 = ds_sub(two_t1, cl1);
        if (!ds_isfinite(cl0) || !ds_isfinite(rad0) || ds_lt(rad0, neg0)
            || !ds_isfinite(cl1) || !ds_isfinite(rad1) || ds_lt(rad1, neg1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra0 = ds_mul(sc0, ds_sub(t0, ds_sqrt(ds_max_zero(rad0))));
        ra1 = ds_mul(sc1, ds_sub(t1, ds_sqrt(ds_max_zero(rad1))));
        if (use_direct2) {
            s0 = ds_add(ds_mul(m00_2, ra0), ds_mul(m01_2, ra1));
            s1 = ds_add(ds_mul(m10_2, ra0), ds_mul(m00_2, ra1));
        } else {
            s0 = ra0; s1 = ra1;
            Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f};
            for (uint order = 1u; order <= lu.expansion_order; order++) {
                if ((order & 1u) == 1u) {
                    rb0 = ds_mul(a01, ra1);
                    rb1 = ds_mul(a10, ra0);
                    s0 = ds_add(s0, rb0);
                    s1 = ds_add(s1, rb1);
                } else {
                    ra0 = ds_mul(a01, rb1);
                    ra1 = ds_mul(a10, rb0);
                    s0 = ds_add(s0, ra0);
                    s1 = ds_add(s1, ra1);
                }
            }
        }
        if (!ds_isfinite(s0) || !ds_isfinite(s1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        sf0 = ds_mul(sc0, s0);
        x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
        x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
        sf1 = ds_mul(sc1, s1);
        x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
        x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));
        if (iter >= lu.rotations) {
            Ds3 bc0 = ds3_sub(x0, x1);
            Ds3 bc1 = ds3_sub(x0, x2);
            Ds l0 = ds3_dot(bc0, bc0);
            Ds l1 = ds3_dot(bc1, bc1);
            if (!ds_isfinite(l0) || ds_lt(l0, zero) || !ds_isfinite(l1) || ds_lt(l1, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1));
            if (!ds_isfinite(df0) || !ds_isfinite(df1)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(df0, ds_mul(tol, t0)) && !ds_gt(df1, ds_mul(tol, t1));
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds3 bc0 = ds3_sub(x0, x1);
        Ds3 bc1 = ds3_sub(x0, x2);
        Ds l0 = ds3_dot(bc0, bc0);
        Ds l1 = ds3_dot(bc1, bc1);
        if (!ds_isfinite(l0) || ds_lt(l0, zero) || !ds_isfinite(l1) || ds_lt(l1, zero)) {
            finite = false;
        } else {
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), t0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), t1));
            if (!ds_isfinite(df0) || !ds_isfinite(df1)) {
                finite = false;
            } else {
                within = !ds_gt(df0, ds_mul(final_lim, t0)) && !ds_gt(df1, ds_mul(final_lim, t1));
            }
        }
    }
    if (!finite || !within || !ds3_isfinite(x0) || !ds3_isfinite(x1) || !ds3_isfinite(x2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    atoms[g0].hi = packed_float3(x0.x.hi, x0.y.hi, x0.z.hi);
    atoms[g0].lo = packed_float3(x0.x.lo, x0.y.lo, x0.z.lo);
    atoms[g1].hi = packed_float3(x1.x.hi, x1.y.hi, x1.z.hi);
    atoms[g1].lo = packed_float3(x1.x.lo, x1.y.lo, x1.z.lo);
    atoms[g2].hi = packed_float3(x2.x.hi, x2.y.hi, x2.z.hi);
    atoms[g2].lo = packed_float3(x2.x.lo, x2.y.lo, x2.z.lo);
}

// Register-slim bit-identical Ds LINCS solver for canonical 3-bond star components
// (`n_atoms == 4, n_constr == 3, n_couplings == 6`, bonds `(0,1),(0,2),(0,3)`, e.g. CH3/NH3+):
// reloads static `comp_atoms`/`constrs` from L1 instead of holding 24 extra live registers.
// Cold fallback for near-singular (`|det3| < 0.1`) or non-standard (`max_rotations == 0`
// or `fatal < tol`) star-3 LINCS components. Kept out-of-line so the common direct-3x3 path
// keeps register pressure minimal.
__attribute__((noinline))
static void lincs_star3_cold(device Atom *atoms,
                             const device GpuLincsAtom *comp_atoms,
                             const device GpuLincsConstr *constrs,
                             device atomic_uint *batch_error_flag,
                             constant LincsUniforms &lu,
                             uint a_off,
                             uint c_off,
                             Ds3 x0, Ds3 x1, Ds3 x2, Ds3 x3,
                             Ds3 d0, Ds3 d1, Ds3 d2,
                             Ds a01, Ds a02, Ds a12,
                             bool use_direct3,
                             Ds m00, Ds m11, Ds m22, Ds m01, Ds m02, Ds m12) {
    Ds two = Ds{2.0f, 0.0f};
    GpuLincsConstr c0 = constrs[c_off + 0u];
    GpuLincsConstr c1 = constrs[c_off + 1u];
    GpuLincsConstr c2 = constrs[c_off + 2u];
    Ds sc0 = Ds{c0.scale_hi, c0.scale_lo};
    Ds sc1 = Ds{c1.scale_hi, c1.scale_lo};
    Ds sc2 = Ds{c2.scale_hi, c2.scale_lo};
    Ds tk0 = Ds{c0.target_hi, c0.target_lo};
    Ds tk1 = Ds{c1.target_hi, c1.target_lo};
    Ds tk2 = Ds{c2.target_hi, c2.target_lo};
    Ds im0 = Ds{comp_atoms[a_off + 0u].inv_m_hi, comp_atoms[a_off + 0u].inv_m_lo};
    Ds im1 = Ds{comp_atoms[a_off + 1u].inv_m_hi, comp_atoms[a_off + 1u].inv_m_lo};
    Ds im2 = Ds{comp_atoms[a_off + 2u].inv_m_hi, comp_atoms[a_off + 2u].inv_m_lo};
    Ds im3 = Ds{comp_atoms[a_off + 3u].inv_m_hi, comp_atoms[a_off + 3u].inv_m_lo};

    Ds ra0 = ds_mul(sc0, ds_sub(ds3_dot(d0, ds3_sub(x0, x1)), tk0));
    Ds ra1 = ds_mul(sc1, ds_sub(ds3_dot(d1, ds3_sub(x0, x2)), tk1));
    Ds ra2 = ds_mul(sc2, ds_sub(ds3_dot(d2, ds3_sub(x0, x3)), tk2));
    if (!ds_isfinite(ra0) || !ds_isfinite(ra1) || !ds_isfinite(ra2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds s0, s1, s2;
    if (use_direct3) {
        s0 = ds_add(ds_add(ds_mul(m00, ra0), ds_mul(m01, ra1)), ds_mul(m02, ra2));
        s1 = ds_add(ds_add(ds_mul(m01, ra0), ds_mul(m11, ra1)), ds_mul(m12, ra2));
        s2 = ds_add(ds_add(ds_mul(m02, ra0), ds_mul(m12, ra1)), ds_mul(m22, ra2));
    } else {
        s0 = ra0; s1 = ra1; s2 = ra2;
        Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f}, rb2 = Ds{0.0f, 0.0f};
        for (uint order = 1u; order <= lu.expansion_order; order++) {
            if ((order & 1u) == 1u) {
                rb0 = ds_add(ds_mul(a01, ra1), ds_mul(a02, ra2));
                rb1 = ds_add(ds_mul(a01, ra0), ds_mul(a12, ra2));
                rb2 = ds_add(ds_mul(a02, ra0), ds_mul(a12, ra1));
                s0 = ds_add(s0, rb0);
                s1 = ds_add(s1, rb1);
                s2 = ds_add(s2, rb2);
            } else {
                ra0 = ds_add(ds_mul(a01, rb1), ds_mul(a02, rb2));
                ra1 = ds_add(ds_mul(a01, rb0), ds_mul(a12, rb2));
                ra2 = ds_add(ds_mul(a02, rb0), ds_mul(a12, rb1));
                s0 = ds_add(s0, ra0);
                s1 = ds_add(s1, ra1);
                s2 = ds_add(s2, ra2);
            }
        }
    }
    if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds sf0 = ds_mul(sc0, s0);
    x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
    x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
    Ds sf1 = ds_mul(sc1, s1);
    x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
    x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));
    Ds sf2 = ds_mul(sc2, s2);
    x0 = ds3_sub(x0, ds3_scale(d2, ds_mul(sf2, im0)));
    x3 = ds3_add(x3, ds3_scale(d2, ds_mul(sf2, im3)));

    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    Ds final_lim = ds_lt(fatal, tol) ? fatal : tol;
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds tk0_2 = ds_sqr(tk0), tk1_2 = ds_sqr(tk1), tk2_2 = ds_sqr(tk2);
    Ds two_tk0_2 = ds_mul(two, tk0_2), two_tk1_2 = ds_mul(two, tk1_2), two_tk2_2 = ds_mul(two, tk2_2);
    Ds dom0 = ds_neg(ds_mul(dom_tol, tk0_2)), dom1 = ds_neg(ds_mul(dom_tol, tk1_2)), dom2 = ds_neg(ds_mul(dom_tol, tk2_2));
    Ds tol0 = ds_mul(tol, tk0), tol1 = ds_mul(tol, tk1), tol2 = ds_mul(tol, tk2);
    bool within = false;
    bool finite = true;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br = ds3_sub(x0, x1);
        Ds cl = ds3_dot(br, br);
        Ds rad = ds_sub(two_tk0_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom0)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra0 = ds_mul(sc0, ds_sub(tk0, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x2);
        cl = ds3_dot(br, br);
        rad = ds_sub(two_tk1_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra1 = ds_mul(sc1, ds_sub(tk1, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x3);
        cl = ds3_dot(br, br);
        rad = ds_sub(two_tk2_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom2)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra2 = ds_mul(sc2, ds_sub(tk2, ds_sqrt(ds_max_zero(rad))));

        if (use_direct3) {
            s0 = ds_add(ds_add(ds_mul(m00, ra0), ds_mul(m01, ra1)), ds_mul(m02, ra2));
            s1 = ds_add(ds_add(ds_mul(m01, ra0), ds_mul(m11, ra1)), ds_mul(m12, ra2));
            s2 = ds_add(ds_add(ds_mul(m02, ra0), ds_mul(m12, ra1)), ds_mul(m22, ra2));
        } else {
            s0 = ra0; s1 = ra1; s2 = ra2;
            Ds rb0 = Ds{0.0f, 0.0f}, rb1 = Ds{0.0f, 0.0f}, rb2 = Ds{0.0f, 0.0f};
            for (uint order = 1u; order <= lu.expansion_order; order++) {
                if ((order & 1u) == 1u) {
                    rb0 = ds_add(ds_mul(a01, ra1), ds_mul(a02, ra2));
                    rb1 = ds_add(ds_mul(a01, ra0), ds_mul(a12, ra2));
                    rb2 = ds_add(ds_mul(a02, ra0), ds_mul(a12, ra1));
                    s0 = ds_add(s0, rb0);
                    s1 = ds_add(s1, rb1);
                    s2 = ds_add(s2, rb2);
                } else {
                    ra0 = ds_add(ds_mul(a01, rb1), ds_mul(a02, rb2));
                    ra1 = ds_add(ds_mul(a01, rb0), ds_mul(a12, rb2));
                    ra2 = ds_add(ds_mul(a02, rb0), ds_mul(a12, rb1));
                    s0 = ds_add(s0, ra0);
                    s1 = ds_add(s1, ra1);
                    s2 = ds_add(s2, ra2);
                }
            }
        }
        if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        sf0 = ds_mul(sc0, s0);
        x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
        x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
        sf1 = ds_mul(sc1, s1);
        x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
        x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));
        sf2 = ds_mul(sc2, s2);
        x0 = ds3_sub(x0, ds3_scale(d2, ds_mul(sf2, im0)));
        x3 = ds3_add(x3, ds3_scale(d2, ds_mul(sf2, im3)));
        if (iter >= lu.rotations) {
            Ds3 bc0 = ds3_sub(x0, x1);
            Ds3 bc1 = ds3_sub(x0, x2);
            Ds3 bc2 = ds3_sub(x0, x3);
            Ds l0 = ds3_dot(bc0, bc0);
            Ds l1 = ds3_dot(bc1, bc1);
            Ds l2 = ds3_dot(bc2, bc2);
            if (!ds_isfinite(l0) || ds_lt(l0, zero)
                || !ds_isfinite(l1) || ds_lt(l1, zero)
                || !ds_isfinite(l2) || ds_lt(l2, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), tk0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), tk1));
            Ds df2 = ds_abs(ds_sub(ds_sqrt(l2), tk2));
            if (!ds_isfinite(df0) || !ds_isfinite(df1) || !ds_isfinite(df2)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(df0, tol0) && !ds_gt(df1, tol1) && !ds_gt(df2, tol2);
            if (within) {
                break;
            }
        }
    }
    if (lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        Ds3 bc0 = ds3_sub(x0, x1);
        Ds3 bc1 = ds3_sub(x0, x2);
        Ds3 bc2 = ds3_sub(x0, x3);
        Ds l0 = ds3_dot(bc0, bc0);
        Ds l1 = ds3_dot(bc1, bc1);
        Ds l2 = ds3_dot(bc2, bc2);
        if (!ds_isfinite(l0) || ds_lt(l0, zero)
            || !ds_isfinite(l1) || ds_lt(l1, zero)
            || !ds_isfinite(l2) || ds_lt(l2, zero)) {
            finite = false;
        } else {
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), tk0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), tk1));
            Ds df2 = ds_abs(ds_sub(ds_sqrt(l2), tk2));
            if (!ds_isfinite(df0) || !ds_isfinite(df1) || !ds_isfinite(df2)) {
                finite = false;
            } else {
                within = !ds_gt(df0, ds_mul(final_lim, tk0))
                      && !ds_gt(df1, ds_mul(final_lim, tk1))
                      && !ds_gt(df2, ds_mul(final_lim, tk2));
            }
        }
    }
    if (!finite || !within
        || !ds3_isfinite(x0) || !ds3_isfinite(x1) || !ds3_isfinite(x2) || !ds3_isfinite(x3)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    uint g0 = comp_atoms[a_off + 0u].global_atom;
    uint g1 = comp_atoms[a_off + 1u].global_atom;
    uint g2 = comp_atoms[a_off + 2u].global_atom;
    uint g3 = comp_atoms[a_off + 3u].global_atom;
    atoms[g0].hi = packed_float3(x0.x.hi, x0.y.hi, x0.z.hi);
    atoms[g0].lo = packed_float3(x0.x.lo, x0.y.lo, x0.z.lo);
    atoms[g1].hi = packed_float3(x1.x.hi, x1.y.hi, x1.z.hi);
    atoms[g1].lo = packed_float3(x1.x.lo, x1.y.lo, x1.z.lo);
    atoms[g2].hi = packed_float3(x2.x.hi, x2.y.hi, x2.z.hi);
    atoms[g2].lo = packed_float3(x2.x.lo, x2.y.lo, x2.z.lo);
    atoms[g3].hi = packed_float3(x3.x.hi, x3.y.hi, x3.z.hi);
    atoms[g3].lo = packed_float3(x3.x.lo, x3.y.lo, x3.z.lo);
}

kernel void lincs_star3_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid >= lu.n_star3) {
        return;
    }
    GpuLincsComp comp = comps[lu.n_single + lu.n_star2 + tid];
    uint a_off = comp.atom_offset;
    uint c_off = comp.constr_offset;
    GpuLincsAtom la0 = comp_atoms[a_off + 0u];
    GpuLincsAtom la1 = comp_atoms[a_off + 1u];
    GpuLincsAtom la2 = comp_atoms[a_off + 2u];
    GpuLincsAtom la3 = comp_atoms[a_off + 3u];
    uint g0 = la0.global_atom;
    uint g1 = la1.global_atom;
    uint g2 = la2.global_atom;
    uint g3 = la3.global_atom;
    Ds3 x0 = load_atom_ds3(atoms, g0);
    Ds3 x1 = load_atom_ds3(atoms, g1);
    Ds3 x2 = load_atom_ds3(atoms, g2);
    Ds3 x3 = load_atom_ds3(atoms, g3);
    Ds3 o0 = load_f4_ds3(x_old_hi, x_old_lo, g0);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    Ds3 b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, g1));
    Ds l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d0 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, g2));
    l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d1 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    b_tmp = ds3_sub(o0, load_f4_ds3(x_old_hi, x_old_lo, g3));
    l2_tmp = ds3_dot(b_tmp, b_tmp);
    if (!ds_isfinite(l2_tmp) || ds_le(l2_tmp, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds3 d2 = ds3_scale(b_tmp, ds_rsqrt(l2_tmp));
    GpuLincsConstr c0 = constrs[c_off + 0u];
    GpuLincsConstr c1 = constrs[c_off + 1u];
    GpuLincsConstr c2 = constrs[c_off + 2u];
    GpuLincsCoup p01 = coups[c0.coup_start];
    GpuLincsCoup p02 = coups[c0.coup_start + 1u];
    GpuLincsCoup p12 = coups[c1.coup_start + 1u];
    Ds a01 = ds_mul(Ds{p01.pre_hi, p01.pre_lo}, ds3_dot(d0, d1));
    Ds a02 = ds_mul(Ds{p02.pre_hi, p02.pre_lo}, ds3_dot(d0, d2));
    Ds a12 = ds_mul(Ds{p12.pre_hi, p12.pre_lo}, ds3_dot(d1, d2));
    if (!ds_isfinite(a01) || !ds_isfinite(a02) || !ds_isfinite(a12)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }

    // Precompute exact 3x3 symmetric inverse of (I - A) for star3; route near-singular
    // or non-standard configurations through the out-of-line cold path.
    Ds one_v = Ds{1.0f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds a01_2 = ds_sqr(a01);
    Ds a02_2 = ds_sqr(a02);
    Ds a12_2 = ds_sqr(a12);
    Ds det3 = ds_sub(
        ds_sub(ds_sub(ds_sub(one_v, a01_2), a02_2), a12_2),
        ds_mul(two, ds_mul(ds_mul(a01, a02), a12)));
    bool use_direct3 = isfinite(det3.hi) && fabs(det3.hi) >= 0.1f;
    Ds inv_det3 = use_direct3 ? ds_div(one_v, det3) : one_v;
    Ds m00 = ds_mul(ds_sub(one_v, a12_2), inv_det3);
    Ds m11 = ds_mul(ds_sub(one_v, a02_2), inv_det3);
    Ds m22 = ds_mul(ds_sub(one_v, a01_2), inv_det3);
    Ds m01 = ds_mul(ds_add(a01, ds_mul(a02, a12)), inv_det3);
    Ds m02 = ds_mul(ds_add(a02, ds_mul(a01, a12)), inv_det3);
    Ds m12 = ds_mul(ds_add(a12, ds_mul(a01, a02)), inv_det3);

    Ds tol = Ds{lu.tol_hi, lu.tol_lo};
    Ds fatal = Ds{lu.fatal_hi, lu.fatal_lo};
    if (!use_direct3 || lu.max_rotations == 0u || ds_lt(fatal, tol)) {
        lincs_star3_cold(atoms, comp_atoms, constrs, batch_error_flag, lu,
                         a_off, c_off, x0, x1, x2, x3, d0, d1, d2,
                         a01, a02, a12, use_direct3, m00, m11, m22, m01, m02, m12);
        return;
    }

    // Hot direct-3x3 path: zero Neumann code, zero repeated global loads.
    Ds sc0 = Ds{c0.scale_hi, c0.scale_lo};
    Ds sc1 = Ds{c1.scale_hi, c1.scale_lo};
    Ds sc2 = Ds{c2.scale_hi, c2.scale_lo};
    Ds tk0 = Ds{c0.target_hi, c0.target_lo};
    Ds tk1 = Ds{c1.target_hi, c1.target_lo};
    Ds tk2 = Ds{c2.target_hi, c2.target_lo};
    Ds im0 = Ds{la0.inv_m_hi, la0.inv_m_lo};
    Ds im1 = Ds{la1.inv_m_hi, la1.inv_m_lo};
    Ds im2 = Ds{la2.inv_m_hi, la2.inv_m_lo};
    Ds im3 = Ds{la3.inv_m_hi, la3.inv_m_lo};

    // 1. Linear step.
    Ds ra0 = ds_mul(sc0, ds_sub(ds3_dot(d0, ds3_sub(x0, x1)), tk0));
    Ds ra1 = ds_mul(sc1, ds_sub(ds3_dot(d1, ds3_sub(x0, x2)), tk1));
    Ds ra2 = ds_mul(sc2, ds_sub(ds3_dot(d2, ds3_sub(x0, x3)), tk2));
    if (!ds_isfinite(ra0) || !ds_isfinite(ra1) || !ds_isfinite(ra2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds s0 = ds_add(ds_add(ds_mul(m00, ra0), ds_mul(m01, ra1)), ds_mul(m02, ra2));
    Ds s1 = ds_add(ds_add(ds_mul(m01, ra0), ds_mul(m11, ra1)), ds_mul(m12, ra2));
    Ds s2 = ds_add(ds_add(ds_mul(m02, ra0), ds_mul(m12, ra1)), ds_mul(m22, ra2));
    if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    Ds sf0 = ds_mul(sc0, s0);
    x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
    x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
    Ds sf1 = ds_mul(sc1, s1);
    x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
    x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));
    Ds sf2 = ds_mul(sc2, s2);
    x0 = ds3_sub(x0, ds3_scale(d2, ds_mul(sf2, im0)));
    x3 = ds3_add(x3, ds3_scale(d2, ds_mul(sf2, im3)));

    // 2. Rotational corrections (invariants hoisted out of loop).
    Ds dom_tol = Ds{1.0e-12f, 0.0f};
    Ds zero = Ds{0.0f, 0.0f};
    Ds tk0_2 = ds_sqr(tk0), tk1_2 = ds_sqr(tk1), tk2_2 = ds_sqr(tk2);
    Ds two_tk0_2 = ds_mul(two, tk0_2);
    Ds two_tk1_2 = ds_mul(two, tk1_2);
    Ds two_tk2_2 = ds_mul(two, tk2_2);
    Ds dom0 = ds_neg(ds_mul(dom_tol, tk0_2));
    Ds dom1 = ds_neg(ds_mul(dom_tol, tk1_2));
    Ds dom2 = ds_neg(ds_mul(dom_tol, tk2_2));
    Ds tol0 = ds_mul(tol, tk0);
    Ds tol1 = ds_mul(tol, tk1);
    Ds tol2 = ds_mul(tol, tk2);
    bool within = false;
    for (uint iter = 1u; iter <= lu.max_rotations; iter++) {
        Ds3 br = ds3_sub(x0, x1);
        Ds cl = ds3_dot(br, br);
        Ds rad = ds_sub(two_tk0_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom0)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra0 = ds_mul(sc0, ds_sub(tk0, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x2);
        cl = ds3_dot(br, br);
        rad = ds_sub(two_tk1_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom1)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra1 = ds_mul(sc1, ds_sub(tk1, ds_sqrt(ds_max_zero(rad))));

        br = ds3_sub(x0, x3);
        cl = ds3_dot(br, br);
        rad = ds_sub(two_tk2_2, cl);
        if (!ds_isfinite(cl) || !ds_isfinite(rad) || ds_lt(rad, dom2)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        ra2 = ds_mul(sc2, ds_sub(tk2, ds_sqrt(ds_max_zero(rad))));

        s0 = ds_add(ds_add(ds_mul(m00, ra0), ds_mul(m01, ra1)), ds_mul(m02, ra2));
        s1 = ds_add(ds_add(ds_mul(m01, ra0), ds_mul(m11, ra1)), ds_mul(m12, ra2));
        s2 = ds_add(ds_add(ds_mul(m02, ra0), ds_mul(m12, ra1)), ds_mul(m22, ra2));
        if (!ds_isfinite(s0) || !ds_isfinite(s1) || !ds_isfinite(s2)) {
            atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
            return;
        }
        sf0 = ds_mul(sc0, s0);
        x0 = ds3_sub(x0, ds3_scale(d0, ds_mul(sf0, im0)));
        x1 = ds3_add(x1, ds3_scale(d0, ds_mul(sf0, im1)));
        sf1 = ds_mul(sc1, s1);
        x0 = ds3_sub(x0, ds3_scale(d1, ds_mul(sf1, im0)));
        x2 = ds3_add(x2, ds3_scale(d1, ds_mul(sf1, im2)));
        sf2 = ds_mul(sc2, s2);
        x0 = ds3_sub(x0, ds3_scale(d2, ds_mul(sf2, im0)));
        x3 = ds3_add(x3, ds3_scale(d2, ds_mul(sf2, im3)));
        if (iter >= lu.rotations) {
            Ds3 bc0 = ds3_sub(x0, x1);
            Ds3 bc1 = ds3_sub(x0, x2);
            Ds3 bc2 = ds3_sub(x0, x3);
            Ds l0 = ds3_dot(bc0, bc0);
            Ds l1 = ds3_dot(bc1, bc1);
            Ds l2 = ds3_dot(bc2, bc2);
            if (!ds_isfinite(l0) || ds_lt(l0, zero)
                || !ds_isfinite(l1) || ds_lt(l1, zero)
                || !ds_isfinite(l2) || ds_lt(l2, zero)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            Ds df0 = ds_abs(ds_sub(ds_sqrt(l0), tk0));
            Ds df1 = ds_abs(ds_sub(ds_sqrt(l1), tk1));
            Ds df2 = ds_abs(ds_sub(ds_sqrt(l2), tk2));
            if (!ds_isfinite(df0) || !ds_isfinite(df1) || !ds_isfinite(df2)) {
                atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
                return;
            }
            within = !ds_gt(df0, tol0) && !ds_gt(df1, tol1) && !ds_gt(df2, tol2);
            if (within) {
                break;
            }
        }
    }
    if (!within
        || !ds3_isfinite(x0) || !ds3_isfinite(x1) || !ds3_isfinite(x2) || !ds3_isfinite(x3)) {
        atomic_fetch_or_explicit(batch_error_flag, 2u, memory_order_relaxed);
        return;
    }
    atoms[g0].hi = packed_float3(x0.x.hi, x0.y.hi, x0.z.hi);
    atoms[g0].lo = packed_float3(x0.x.lo, x0.y.lo, x0.z.lo);
    atoms[g1].hi = packed_float3(x1.x.hi, x1.y.hi, x1.z.hi);
    atoms[g1].lo = packed_float3(x1.x.lo, x1.y.lo, x1.z.lo);
    atoms[g2].hi = packed_float3(x2.x.hi, x2.y.hi, x2.z.hi);
    atoms[g2].lo = packed_float3(x2.x.lo, x2.y.lo, x2.z.lo);
    atoms[g3].hi = packed_float3(x3.x.hi, x3.y.hi, x3.z.hi);
    atoms[g3].lo = packed_float3(x3.x.lo, x3.y.lo, x3.z.lo);
}

kernel void lincs_small_components(device Atom *atoms [[buffer(0)]],
                                   const device float4 *x_old_hi [[buffer(1)]],
                                   const device float4 *x_old_lo [[buffer(2)]],
                                   const device GpuLincsComp *comps [[buffer(3)]],
                                   const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                                   const device GpuLincsConstr *constrs [[buffer(5)]],
                                   const device GpuLincsCoup *coups [[buffer(6)]],
                                   device atomic_uint *batch_error_flag [[buffer(7)]],
                                   constant LincsUniforms &lu [[buffer(8)]],
                                   uint tid [[thread_position_in_grid]]) {
    lincs_solve_component<4u, 3u, 6u>(atoms, x_old_hi, x_old_lo, comps, comp_atoms, constrs,
                                      coups, batch_error_flag, lu,
                                      lu.n_single + lu.n_star2 + lu.n_star3 + tid);
}

kernel void lincs_components(device Atom *atoms [[buffer(0)]],
                             const device float4 *x_old_hi [[buffer(1)]],
                             const device float4 *x_old_lo [[buffer(2)]],
                             const device GpuLincsComp *comps [[buffer(3)]],
                             const device GpuLincsAtom *comp_atoms [[buffer(4)]],
                             const device GpuLincsConstr *constrs [[buffer(5)]],
                             const device GpuLincsCoup *coups [[buffer(6)]],
                             device atomic_uint *batch_error_flag [[buffer(7)]],
                             constant LincsUniforms &lu [[buffer(8)]],
                             uint tid [[thread_position_in_grid]]) {
    lincs_solve_component<17u, 16u, 64u>(atoms, x_old_hi, x_old_lo, comps, comp_atoms, constrs,
                                         coups, batch_error_flag, lu,
                                         lu.n_single + lu.n_star2 + lu.n_star3 + tid);
}

// Phase 5b: SETTLE rigid three-site water constraint solver in double-single precision.
kernel void settle_waters(device Atom *atoms [[buffer(0)]],
                          const device float4 *x_old_hi [[buffer(1)]],
                          const device float4 *x_old_lo [[buffer(2)]],
                          const device uint *oxygens [[buffer(3)]],
                          device atomic_uint *batch_error_flag [[buffer(4)]],
                          constant SettleUniforms &su [[buffer(5)]],
                          uint wid [[thread_position_in_grid]]) {
    if (wid >= su.n_waters) {
        return;
    }
    uint o = oxygens[wid];
    Ds3 old_o = load_f4_ds3(x_old_hi, x_old_lo, o);
    Ds3 old_h1 = load_f4_ds3(x_old_hi, x_old_lo, o + 1u);
    Ds3 old_h2 = load_f4_ds3(x_old_hi, x_old_lo, o + 2u);
    Ds3 new_o = load_atom_ds3(atoms, o);
    Ds3 new_h1 = load_atom_ds3(atoms, o + 1u);
    Ds3 new_h2 = load_atom_ds3(atoms, o + 2u);

    Ds3 d_o = ds3_sub(new_o, old_o);
    Ds3 d_h1 = ds3_sub(new_h1, old_h1);
    Ds3 d_h2 = ds3_sub(new_h2, old_h2);
    Ds3 old_oh1 = ds3_sub(old_h1, old_o);
    Ds3 old_oh2 = ds3_sub(old_h2, old_o);

    Ds mo = Ds{su.mass_o_hi, su.mass_o_lo};
    Ds mh = Ds{su.mass_h_hi, su.mass_h_lo};
    Ds inv = Ds{su.inv_total_mass_hi, su.inv_total_mass_lo};
    Ds3 s1 = ds3_add(old_oh1, d_h1);
    Ds3 s2 = ds3_add(old_oh2, d_h2);
    Ds3 center = ds3_scale(
        ds3_add(ds3_add(ds3_scale(d_o, mo), ds3_scale(s1, mh)), ds3_scale(s2, mh)),
        inv);

    Ds3 a1 = ds3_sub(d_o, center);
    Ds3 b1 = ds3_sub(s1, center);
    Ds3 c1 = ds3_sub(s2, center);

    Ds3 axis_z = ds3_cross(old_oh1, old_oh2);
    Ds3 axis_x = ds3_cross(a1, axis_z);
    Ds3 axis_y = ds3_cross(axis_z, axis_x);
    Ds l2x = ds3_dot(axis_x, axis_x);
    Ds l2y = ds3_dot(axis_y, axis_y);
    Ds l2z = ds3_dot(axis_z, axis_z);
    Ds min_pos = Ds{1.0e-30f, 0.0f};
    if (!ds_isfinite(l2x) || !ds_isfinite(l2y) || !ds_isfinite(l2z)
        || ds_le(l2x, min_pos) || ds_le(l2y, min_pos) || ds_le(l2z, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    axis_x = ds3_scale(axis_x, ds_rsqrt(l2x));
    axis_y = ds3_scale(axis_y, ds_rsqrt(l2y));
    axis_z = ds3_scale(axis_z, ds_rsqrt(l2z));

    Ds xb0 = ds3_dot(axis_x, old_oh1);
    Ds yb0 = ds3_dot(axis_y, old_oh1);
    Ds xc0 = ds3_dot(axis_x, old_oh2);
    Ds yc0 = ds3_dot(axis_y, old_oh2);
    Ds za1 = ds3_dot(axis_z, a1);
    Ds xb1 = ds3_dot(axis_x, b1);
    Ds yb1 = ds3_dot(axis_y, b1);
    Ds zb1 = ds3_dot(axis_z, b1);
    Ds xc1 = ds3_dot(axis_x, c1);
    Ds yc1 = ds3_dot(axis_y, c1);
    Ds zc1 = ds3_dot(axis_z, c1);

    Ds ra = Ds{su.ra_hi, su.ra_lo};
    Ds rb = Ds{su.rb_hi, su.rb_lo};
    Ds rc = Ds{su.rc_hi, su.rc_lo};
    Ds dhh = Ds{su.d_hh_hi, su.d_hh_lo};
    Ds one = Ds{1.0f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds four = Ds{4.0f, 0.0f};
    Ds half_v = Ds{0.5f, 0.0f};
    Ds tol = Ds{1.0e-12f, 0.0f};
    Ds unit_lim = ds_add(one, tol);

    Ds sin_phi = ds_div(za1, ra);
    if (!ds_isfinite(sin_phi) || ds_gt(ds_abs(sin_phi), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_phi = ds_clamp_unit(sin_phi);
    Ds cos_phi = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_phi))));
    if (!ds_isfinite(cos_phi) || ds_le(cos_phi, tol)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds sin_psi = ds_div(ds_sub(zb1, zc1), ds_mul(ds_mul(two, rc), cos_phi));
    if (!ds_isfinite(sin_psi) || ds_gt(ds_abs(sin_psi), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_psi = ds_clamp_unit(sin_psi);
    Ds cos_psi = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_psi))));

    Ds ya2 = ds_mul(ra, cos_phi);
    Ds xb2 = ds_neg(ds_mul(rc, cos_psi));
    Ds neg_rb_cphi = ds_neg(ds_mul(rb, cos_phi));
    Ds rc_sp_sf = ds_mul(ds_mul(rc, sin_psi), sin_phi);
    Ds yb2 = ds_sub(neg_rb_cphi, rc_sp_sf);
    Ds yc2 = ds_add(neg_rb_cphi, rc_sp_sf);

    Ds xb2_4 = ds_mul(four, ds_sqr(xb2));
    Ds hh2 = ds_add(ds_add(xb2_4, ds_sqr(ds_sub(yb2, yc2))), ds_sqr(ds_sub(zb1, zc1)));
    Ds dhh2 = ds_sqr(dhh);
    Ds rad1 = ds_add(ds_sub(xb2_4, hh2), dhh2);
    if (!ds_isfinite(rad1) || ds_lt(rad1, ds_neg(ds_mul(tol, dhh2)))) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds delta_x = ds_add(ds_mul(two, xb2), ds_sqrt(ds_max_zero(rad1)));
    xb2 = ds_sub(xb2, ds_mul(half_v, delta_x));

    Ds alpha = ds_add(ds_add(ds_mul(xb2, ds_sub(xb0, xc0)), ds_mul(yb0, yb2)), ds_mul(yc0, yc2));
    Ds beta = ds_add(ds_add(ds_mul(xb2, ds_sub(yc0, yb0)), ds_mul(xb0, yb2)), ds_mul(xc0, yc2));
    Ds gamma = ds_sub(ds_add(ds_sub(ds_mul(xb0, yb1), ds_mul(xb1, yb0)), ds_mul(xc0, yc1)),
                      ds_mul(xc1, yc0));
    Ds ab2 = ds_add(ds_sqr(alpha), ds_sqr(beta));
    if (!ds_isfinite(ab2) || ds_le(ab2, min_pos)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds rad2 = ds_sub(ab2, ds_sqr(gamma));
    if (!ds_isfinite(rad2) || ds_lt(rad2, ds_neg(ds_mul(tol, ab2)))) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    Ds sin_theta = ds_div(ds_sub(ds_mul(alpha, gamma), ds_mul(beta, ds_sqrt(ds_max_zero(rad2)))),
                          ab2);
    if (!ds_isfinite(sin_theta) || ds_gt(ds_abs(sin_theta), unit_lim)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    sin_theta = ds_clamp_unit(sin_theta);
    Ds cos_theta = ds_sqrt(ds_max_zero(ds_sub(one, ds_sqr(sin_theta))));

    Ds3 base_pos = ds3_add(old_o, center);
    Ds xb2_ct = ds_mul(xb2, cos_theta);
    Ds xb2_st = ds_mul(xb2, sin_theta);
    Ds3 w0 = ds3_add(
        base_pos,
        ds3_add(
            ds3_add(ds3_scale(axis_x, ds_neg(ds_mul(ya2, sin_theta))),
                    ds3_scale(axis_y, ds_mul(ya2, cos_theta))),
            ds3_scale(axis_z, za1)));
    Ds3 w1 = ds3_add(
        base_pos,
        ds3_add(
            ds3_add(ds3_scale(axis_x, ds_sub(xb2_ct, ds_mul(yb2, sin_theta))),
                    ds3_scale(axis_y, ds_add(xb2_st, ds_mul(yb2, cos_theta)))),
            ds3_scale(axis_z, zb1)));
    Ds3 w2 = ds3_add(
        base_pos,
        ds3_add(
            ds3_add(ds3_scale(axis_x, ds_sub(ds_neg(xb2_ct), ds_mul(yc2, sin_theta))),
                    ds3_scale(axis_y, ds_add(ds_neg(xb2_st), ds_mul(yc2, cos_theta)))),
            ds3_scale(axis_z, zc1)));
    if (!ds3_isfinite(w0) || !ds3_isfinite(w1) || !ds3_isfinite(w2)) {
        atomic_fetch_or_explicit(batch_error_flag, 4u, memory_order_relaxed);
        return;
    }
    atoms[o + 0u].hi = packed_float3(w0.x.hi, w0.y.hi, w0.z.hi);
    atoms[o + 0u].lo = packed_float3(w0.x.lo, w0.y.lo, w0.z.lo);
    atoms[o + 1u].hi = packed_float3(w1.x.hi, w1.y.hi, w1.z.hi);
    atoms[o + 1u].lo = packed_float3(w1.x.lo, w1.y.lo, w1.z.lo);
    atoms[o + 2u].hi = packed_float3(w2.x.hi, w2.y.hi, w2.z.hi);
    atoms[o + 2u].lo = packed_float3(w2.x.lo, w2.y.lo, w2.z.lo);
}

// Phase 6: mirrors water coordinates to `atoms[natom + i]`, writes optional
// post-integration trajectory snapshot, updates `v = (x - x_old) / dt` when
// constraints exist, checks hot atoms (`k > ekinmax`), and reduces 4 kinetic
// energy channels per threadgroup in double-single precision.
// Exact software IEEE-754 binary64 (`ulong`) round-trip helpers so GPU-resident
// `Ds` positions (relative to `origin`) and velocities are canonicalized at the
// end of each step to fixed points of `final.re` write + restart upload
// (`download_positions_from_atoms` -> `upload_positions` and
// `download_velocities` -> `upload_velocities`), so a run continued from its
// restart file matches an uninterrupted run.
static inline ulong sw_f32_to_f64(float f) {
    uint u = as_type<uint>(f);
    ulong sign = ulong(u & 0x80000000u) << 32ul;
    uint exp = (u >> 23u) & 0xffu;
    uint frac = u & 0x7fffffu;
    if (exp == 0xffu) {
        return sign | (0x7fful << 52ul) | (ulong(frac) << 29ul);
    }
    if (exp == 0u) {
        if (frac == 0u) {
            return sign;
        }
        uint sh = clz(frac) - 8u;
        uint m = (frac << sh) & 0x7fffffu;
        return sign | (ulong(897u - sh) << 52ul) | (ulong(m) << 29ul);
    }
    return sign | ((ulong(exp) + 896ul) << 52ul) | (ulong(frac) << 29ul);
}

static inline float sw_f64_to_f32(ulong d) {
    uint sign = uint(d >> 63ul) << 31u;
    uint exp = uint((d >> 52ul) & 0x7fful);
    ulong frac = d & 0xffffffffffffful;
    if (exp == 0x7ffu) {
        return as_type<float>(sign | ((frac == 0ul) ? 0x7f800000u : 0x7fc00000u));
    }
    if (exp == 0u) {
        return as_type<float>(sign);
    }
    int e32 = int(exp) - 896;
    ulong sig = (1ul << 52ul) | frac;
    if (e32 >= 255) {
        return as_type<float>(sign | 0x7f800000u);
    }
    if (e32 >= 1) {
        uint q = uint(sig >> 29ul);
        ulong rem = sig & ((1ul << 29ul) - 1ul);
        ulong half_ulp = 1ul << 28ul;
        if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) {
            q += 1u;
        }
        if (q == 0x1000000u) {
            q = 0x800000u;
            e32 += 1;
            if (e32 >= 255) {
                return as_type<float>(sign | 0x7f800000u);
            }
        }
        return as_type<float>(sign | (uint(e32) << 23u) | (q & 0x7fffffu));
    }
    int shift = 30 - e32;
    if (shift > 54) {
        return as_type<float>(sign);
    }
    uint q = (shift >= 53) ? 0u : uint(sig >> ulong(shift));
    ulong half_ulp = 1ul << ulong(shift - 1);
    ulong rem = sig & ((half_ulp << 1ul) - 1ul);
    if (rem > half_ulp || (rem == half_ulp && (q & 1u) != 0u)) {
        q += 1u;
    }
    return as_type<float>(sign | q);
}

static inline ulong sw_f64_add(ulong a, ulong b) {
    uint sa = uint(a >> 63ul);
    uint sb = uint(b >> 63ul);
    uint ea = uint((a >> 52ul) & 0x7fful);
    uint eb = uint((b >> 52ul) & 0x7fful);
    ulong fa = a & 0xffffffffffffful;
    ulong fb = b & 0xffffffffffffful;
    if (ea == 0x7ffu || eb == 0x7ffu) {
        if ((ea == 0x7ffu && fa != 0ul) || (eb == 0x7ffu && fb != 0ul)) {
            return 0x7ff8000000000000ul;
        }
        if (ea == 0x7ffu && eb == 0x7ffu) {
            return (sa == sb) ? a : 0x7ff8000000000000ul;
        }
        return (ea == 0x7ffu) ? a : b;
    }
    if (ea == 0u && fa == 0ul && eb == 0u && fb == 0ul) {
        return ((sa & sb) != 0u) ? 0x8000000000000000ul : 0ul;
    }
    if (ea == 0u && fa == 0ul) {
        return b;
    }
    if (eb == 0u && fb == 0ul) {
        return a;
    }
    ulong ma_mag = a & 0x7ffffffffffffffful;
    ulong mb_mag = b & 0x7ffffffffffffffful;
    if (ma_mag == mb_mag && sa != sb) {
        return 0ul;
    }
    if (ma_mag < mb_mag) {
        uint ts = sa; sa = sb; sb = ts;
        uint te = ea; ea = eb; eb = te;
        ulong tf = fa; fa = fb; fb = tf;
    }
    int exp_a = (ea == 0u) ? 1 : int(ea);
    ulong sig_a = ((ea == 0u) ? fa : ((1ul << 52ul) | fa)) << 3ul;
    int exp_b = (eb == 0u) ? 1 : int(eb);
    ulong sig_b = ((eb == 0u) ? fb : ((1ul << 52ul) | fb)) << 3ul;
    uint diff = uint(exp_a - exp_b);
    if (diff >= 60u) {
        sig_b = (sig_b != 0ul) ? 1ul : 0ul;
    } else if (diff > 0u) {
        ulong lost = sig_b & ((1ul << ulong(diff)) - 1ul);
        sig_b = (sig_b >> ulong(diff)) | ((lost != 0ul) ? 1ul : 0ul);
    }
    ulong sig = (sa == sb) ? (sig_a + sig_b) : (sig_a - sig_b);
    int exp_r = exp_a;
    if ((sig & (1ul << 56ul)) != 0ul) {
        ulong sticky = sig & 1ul;
        sig = (sig >> 1ul) | sticky;
        exp_r += 1;
    } else if ((sig & (1ul << 55ul)) == 0ul) {
        int need = int(clz(sig)) - 8;
        int max_sh = exp_r - 1;
        int sh = (need < max_sh) ? need : max_sh;
        if (sh > 0) {
            sig <<= ulong(sh);
            exp_r -= sh;
        }
    }
    ulong mant53 = sig >> 3ul;
    ulong grs = sig & 7ul;
    if (grs > 4ul || (grs == 4ul && (mant53 & 1ul) != 0ul)) {
        mant53 += 1ul;
    }
    if ((mant53 & (1ul << 53ul)) != 0ul) {
        mant53 >>= 1ul;
        exp_r += 1;
    }
    if ((mant53 & (1ul << 52ul)) == 0ul) {
        return (ulong(sa) << 63ul) | mant53;
    }
    if (exp_r >= 0x7ff) {
        return (ulong(sa) << 63ul) | (0x7fful << 52ul);
    }
    return (ulong(sa) << 63ul) | (ulong(uint(exp_r)) << 52ul) | (mant53 & 0xffffffffffffful);
}

static inline ulong sw_f64_sub(ulong a, ulong b) {
    return sw_f64_add(a, b ^ 0x8000000000000000ul);
}

// Reference (slow) form: one download (`hi + lo + origin` in binary64) and
// upload (`x - origin` split into f32 hi and lo) round trip.
static inline Ds canon_pos_ds_once_slow(Ds p, ulong origin_bits) {
    ulong s = sw_f64_add(sw_f32_to_f64(p.hi), sw_f32_to_f64(p.lo));
    ulong x = sw_f64_add(s, origin_bits);
    ulong rel = sw_f64_sub(x, origin_bits);
    float hi = sw_f64_to_f32(rel);
    float lo = sw_f64_to_f32(sw_f64_sub(rel, sw_f32_to_f64(hi)));
    return Ds{hi, lo};
}

static inline Ds canon_vel_ds_slow(Ds v) {
    ulong d = sw_f64_add(sw_f32_to_f64(v.hi), sw_f32_to_f64(v.lo));
    float hi = sw_f64_to_f32(d);
    float lo = sw_f64_to_f32(sw_f64_sub(d, sw_f32_to_f64(hi)));
    return Ds{hi, lo};
}

// Fast exact paths for the restart canonicalisation. Each returns false when
// its preconditions do not hold; the caller then runs the software binary64
// path (`*_slow`), so the result is bit-identical by construction there.
static inline float exp2_int(int k) {
    // 2^k for k in [-126, 127] (callers guarantee the range).
    return as_type<float>(uint(k + 127) << 23u);
}

// v * 2^sh for sh >= 0; for sh < 0, the magnitude shifted right with every
// lost bit jammed into bit 0 (sticky), sign restored afterwards.
static inline long canon_jam_shift(long v, int sh) {
    if (sh >= 0) {
        return v << ulong(sh);
    }
    ulong a = ulong(v < 0l ? -v : v);
    uint r = uint(-sh);
    ulong t = (r >= 63u) ? 0ul : (a >> ulong(r));
    ulong lost = (r >= 63u) ? a : (a & ((1ul << ulong(r)) - 1ul));
    t |= (lost != 0ul) ? 1ul : 0ul;
    return (v < 0l) ? -long(t) : long(t);
}

// Rounds the magnitude `a` to `keep` significant bits, ties to even.
static inline ulong canon_rne(ulong a, uint keep) {
    uint b = 64u - uint(clz(a));
    if (b <= keep) {
        return a;
    }
    uint sh = b - keep;
    ulong q = a >> ulong(sh);
    ulong rem = a & ((1ul << ulong(sh)) - 1ul);
    ulong half_ulp = 1ul << ulong(sh - 1u);
    if (rem > half_ulp || (rem == half_ulp && (q & 1ul) != 0ul)) {
        q += 1ul;
    }
    return q << ulong(sh);
}

// `r * 2^f` as f32 for a magnitude `r` with at most 24 significant bits.
static inline float canon_mag_to_f32(ulong r, int f) {
    if (r == 0ul) {
        return 0.0f;
    }
    uint tz = uint(ctz(r));
    return float(uint(r >> ulong(tz))) * exp2_int(int(tz) + f);
}

// The restart round trip in exact 64-bit fixed point, on the signed integer
// `sf` (s = rn64(hi + lo)) and origin `of` in units of 2^f. Download:
// x = rn64(s + origin).
static inline long canon_download(long sf, long of) {
    long t = sf + of;
    ulong xa = canon_rne(ulong(t < 0l ? -t : t), 53u);
    return (t < 0l) ? -long(xa) : long(xa);
}

// Upload: rel = rn64(x - origin), hi = rn32(rel), lo = rn32(rel - hi), and
// hi + lo in units of 2^f. Returns false when rel is zero.
static inline bool canon_upload(long x, long of, int f, thread Ds &out, thread long &s_next) {
    long r = x - of;
    bool rneg = r < 0l;
    ulong ra = canon_rne(ulong(rneg ? -r : r), 53u);
    if (ra == 0ul) {
        return false;
    }
    // rn32 of an integer below 2^63 is the hardware long -> float
    // conversion (round to nearest even); scaling by 2^f is exact.
    long rr = rneg ? -long(ra) : long(ra);
    float hi = float(rr);
    long hi_i = long(hi);
    long d = rr - hi_i;
    float lo = float(d);
    float scale = exp2_int(f);
    out.hi = hi * scale;
    out.lo = lo * scale;
    // hi + lo exactly, in the same units (both are multiples of 2^f).
    s_next = hi_i + long(lo);
    return true;
}

// `canon_pos_ds` (two round trips) in exact 64-bit fixed point. With E the
// larger of the binary exponents of s and origin, every value is an integer
// multiple of 2^(E - 60): s = rn64(hi + lo) (|S| < 2^53 in units of
// 2^(e_hi - 52)) and the origin are shifted 8 bits above that unit when they
// are the larger operand, so the smaller one is either exact or (when its
// exponent is more than 8 below E) jammed into bit 0 while every later
// rounding grid is at least 2^5 units: the round-to-nearest-even decisions
// are the ones binary64 makes on the exact values. The second round trip
// starts from hi + lo of the first, which is exact in the same units.
static inline bool canon_pos_fast(Ds p, ulong ob, thread Ds &out) {
    uint hb = as_type<uint>(p.hi);
    uint lb = as_type<uint>(p.lo);
    int eh_b = int((hb >> 23u) & 0xffu);
    int el_b = int((lb >> 23u) & 0xffu);
    if (eh_b == 0 || eh_b == 255) {
        return false;
    }
    bool lzero = (lb & 0x7fffffffu) == 0u;
    if (!lzero && (el_b == 0 || el_b > eh_b)) {
        return false;
    }
    int eh = eh_b - 127;
    // s = rn64(hi + lo). For a gap of at most 29 binades hi + lo is exact in
    // 53 bits (checked below via |S| < 2^53); otherwise lo lies far below the
    // f64 grid q = 2^(eh - 52) of s (s stays in hi's binade unless hi is a
    // power of two and lo has the opposite sign, which goes slow), hi / q is
    // even, so rn64 rounds lo / q to the nearest integer, ties to even: rint.
    bool opp = ((hb ^ lb) >> 31u) != 0u;
    if (!lzero && (eh_b - el_b) > 29 && (hb & 0x7fffffu) == 0u && opp) {
        return false;
    }
    if (eh < -30 || eh > 40) {
        return false;
    }
    long hm = long((hb & 0x7fffffu) | 0x800000u) << 29ul;
    hm = ((hb >> 31u) != 0u) ? -hm : hm;
    long S = hm + long(rint(p.lo * exp2_int(52 - eh)));
    if (S == 0l || S >= (1l << 53ul) || S <= -(1l << 53ul)) {
        return false;
    }
    uint ob_exp = uint((ob >> 52ul) & 0x7fful);
    bool ozero = (ob & 0x7ffffffffffffffful) == 0ul;
    if (ob_exp == 0x7ffu || (!ozero && ob_exp == 0u)) {
        return false;
    }
    int eo = ozero ? -4000 : int(ob_exp) - 1023;
    long O = ozero ? 0l : long((ob & 0xffffffffffffful) | (1ul << 52ul));
    O = ((ob >> 63ul) != 0ul) ? -O : O;
    // Binary exponent of s itself (hi + lo may cancel when lo is not
    // normalised).
    long sabs = (S < 0l) ? -S : S;
    int es = eh - 52 + (63 - int(clz(ulong(sabs))));
    int e_big = max(es, eo);
    if (e_big > 40) {
        return false;
    }
    int f = e_big - 60;
    long of = canon_jam_shift(O, eo - 52 - f);
    long s2;
    long x1 = canon_download(canon_jam_shift(S, eh - 52 - f), of);
    if (!canon_upload(x1, of, f, out, s2)) {
        return false;
    }
    // Second round trip: when it downloads to the same x, the upload repeats
    // the first one bit for bit.
    long x2 = canon_download(s2, of);
    if (x2 == x1) {
        return true;
    }
    long s3;
    return canon_upload(x2, of, f, out, s3);
}

// `canon_vel_ds` for the common cases. With hi normal and lo normalised
// (fl32(hi + lo) == hi): a binade gap of at most 29 makes hi + lo exact in
// f64, so the round trip returns (hi, lo); a larger gap rounds lo to the f64
// grid of hi + lo, 2^(e_hi - 52), ties to even (rint, as for positions), and
// hi is unchanged. Zero lo becomes +0 as in binary64 (d - hi = +0).
static inline bool canon_vel_fast(Ds v, thread Ds &out) {
    uint hb = as_type<uint>(v.hi);
    uint lb = as_type<uint>(v.lo);
    int eh_b = int((hb >> 23u) & 0xffu);
    int el_b = int((lb >> 23u) & 0xffu);
    bool lzero = (lb & 0x7fffffffu) == 0u;
    if (eh_b == 0 || eh_b == 255) {
        if ((hb & 0x7fffffffu) == 0u && lzero) {
            out = Ds{as_type<float>(hb & lb & 0x80000000u), 0.0f};
            return true;
        }
        return false;
    }
    if (lzero) {
        out = Ds{v.hi, 0.0f};
        return true;
    }
    if (el_b == 0 || v.hi + v.lo != v.hi) {
        return false;
    }
    int gap = eh_b - el_b;
    if (gap <= 29) {
        out = v;
        return true;
    }
    int eh = eh_b - 127;
    if (((hb & 0x7fffffu) == 0u && ((hb ^ lb) >> 31u) != 0u) || eh < -74) {
        return false;
    }
    float k = rint(v.lo * exp2_int(52 - eh));
    out = Ds{v.hi, (k == 0.0f) ? 0.0f : k * exp2_int(eh - 52)};
    return true;
}

static inline Ds canon_pos_ds(Ds p, ulong origin_bits) {
    if (!ds_isfinite(p)) {
        return p;
    }
    Ds out;
    if (!canon_pos_fast(p, origin_bits, out)) {
        out = canon_pos_ds_once_slow(canon_pos_ds_once_slow(p, origin_bits), origin_bits);
    }
    return out;
}

static inline Ds canon_vel_ds(Ds v) {
    if (!ds_isfinite(v)) {
        return v;
    }
    Ds out;
    if (!canon_vel_fast(v, out)) {
        out = canon_vel_ds_slow(v);
    }
    return out;
}

kernel void vel_and_ekin(device Atom *atoms [[buffer(0)]],
                         const device float4 *x_old_hi [[buffer(1)]],
                         const device float4 *x_old_lo [[buffer(2)]],
                         device float4 *v_hi [[buffer(3)]],
                         device float4 *v_lo [[buffer(4)]],
                         const device AtomMeta *atom_meta [[buffer(5)]],
                         device float4 *snap_x_hi [[buffer(6)]],
                         device float4 *snap_x_lo [[buffer(7)]],
                         device float *ke_tg [[buffer(8)]],
                         device atomic_uint *batch_error_flag [[buffer(9)]],
                         constant IntegratorUniforms &iu [[buffer(10)]],
                         constant StepIntUniform &su [[buffer(11)]],
                         device float4 *atoms_f4 [[buffer(12)]],
                         const device uint *atom_to_packed [[buffer(13)]],
                         device float4 *p_a4 [[buffer(14)]],
                         uint tg_id [[threadgroup_position_in_grid]],
                         uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_kh[256u * 4u];
    threadgroup float sh_kl[256u * 4u];

    uint i = tg_id * 256u + ltid;
    Ds k_ch[4];
    for (uint c = 0u; c < 4u; c++) {
        k_ch[c] = Ds{0.0f, 0.0f};
    }
    if (i < iu.natom) {
        Atom a = atoms[i];
        float3 xh = float3(a.hi);
        float3 xl = float3(a.lo);
        Ds3 x_new = Ds3{Ds{xh.x, xl.x}, Ds{xh.y, xl.y}, Ds{xh.z, xl.z}};
        Ds3 v_new;
        if (iu.has_constraints != 0u) {
            Ds3 x_old = load_f4_ds3(x_old_hi, x_old_lo, i);
            Ds inv_dt = Ds{iu.inv_dt_hi, iu.inv_dt_lo};
            v_new = ds3_scale(ds3_sub(x_new, x_old), inv_dt);
        } else {
            v_new = load_f4_ds3(v_hi, v_lo, i);
        }
        ulong ox = (ulong(iu.origin_bits_hi[0]) << 32ul) | ulong(iu.origin_bits_lo[0]);
        ulong oy = (ulong(iu.origin_bits_hi[1]) << 32ul) | ulong(iu.origin_bits_lo[1]);
        ulong oz = (ulong(iu.origin_bits_hi[2]) << 32ul) | ulong(iu.origin_bits_lo[2]);
        x_new.x = canon_pos_ds(x_new.x, ox);
        x_new.y = canon_pos_ds(x_new.y, oy);
        x_new.z = canon_pos_ds(x_new.z, oz);
        xh = float3(x_new.x.hi, x_new.y.hi, x_new.z.hi);
        xl = float3(x_new.x.lo, x_new.y.lo, x_new.z.lo);
        atoms[i].hi = packed_float3(xh);
        atoms[i].lo = packed_float3(xl);
        atoms_f4[i] = float4(xh, a.q);
        if (i >= iu.nat_solute) {
            atoms[iu.natom + i].hi = packed_float3(xh);
            atoms[iu.natom + i].lo = packed_float3(xl);
            atoms_f4[iu.natom + i] = float4(xh, atoms[iu.natom + i].q);
        } else if (iu.pack_solute != 0u) {
            uint p = atom_to_packed[i];
            if (p != 0xffffffffu) {
                p_a4[p] = float4(xh, a.q);
            }
        }
        if (su.trj_slot >= 0) {
            uint base = uint(su.trj_slot) * iu.natom + i;
            snap_x_hi[base] = float4(xh, 0.0f);
            snap_x_lo[base] = float4(xl, 0.0f);
        }
        v_new.x = canon_vel_ds(v_new.x);
        v_new.y = canon_vel_ds(v_new.y);
        v_new.z = canon_vel_ds(v_new.z);
        v_hi[i] = float4(v_new.x.hi, v_new.y.hi, v_new.z.hi, 0.0f);
        v_lo[i] = float4(v_new.x.lo, v_new.y.lo, v_new.z.lo, 0.0f);
        AtomMeta m = atom_meta[i];
        Ds mass = Ds{m.mass_hi, m.mass_lo};
        Ds v2 = ds3_dot(v_new, v_new);
        Ds k = ds_mul(ds_mul(Ds{0.5f, 0.0f}, mass), v2);
        Ds ekinmax = Ds{iu.ekinmax_hi, iu.ekinmax_lo};
        if (!ds3_isfinite(x_new) || !ds3_isfinite(v_new) || !ds_isfinite(k) || ds_gt(k, ekinmax)) {
            atomic_fetch_or_explicit(batch_error_flag, 8u, memory_order_relaxed);
        } else {
            uint is_solvent = m.group_flags & 1u;
            uint is_excl = (m.group_flags >> 1u) & 1u;
            uint ch = (is_excl << 1u) | is_solvent;
            k_ch[ch] = k;
        }
    }
    for (uint c = 0u; c < 4u; c++) {
        sh_kh[4u * ltid + c] = k_ch[c].hi;
        sh_kl[4u * ltid + c] = k_ch[c].lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (ltid < stride) {
            uint a = 4u * ltid;
            uint b = 4u * (ltid + stride);
            for (uint c = 0u; c < 4u; c++) {
                Ds s = ds_add(Ds{sh_kh[a + c], sh_kl[a + c]}, Ds{sh_kh[b + c], sh_kl[b + c]});
                sh_kh[a + c] = s.hi;
                sh_kl[a + c] = s.lo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid < 4u) {
        device float *dst = ke_tg + 8u * tg_id;
        dst[2u * ltid] = sh_kh[ltid];
        dst[2u * ltid + 1u] = sh_kl[ltid];
    }
}

// Startup kinetic-energy TG reduction from uploaded `(v_hi, v_lo)` so the initial
// / restarted `thermo_state[0]` before step 0 is computed by the exact same GPU
// `Ds` reduction and `temp_update` kernel as inter-step updates inside a batch.
kernel void init_ekin(const device Atom *atoms [[buffer(0)]],
                      const device float4 *v_hi [[buffer(1)]],
                      const device float4 *v_lo [[buffer(2)]],
                      const device AtomMeta *atom_meta [[buffer(3)]],
                      device float *ke_tg [[buffer(4)]],
                      device atomic_uint *batch_error_flag [[buffer(5)]],
                      constant IntegratorUniforms &iu [[buffer(6)]],
                      uint tg_id [[threadgroup_position_in_grid]],
                      uint ltid [[thread_index_in_threadgroup]]) {
    threadgroup float sh_kh[256u * 4u];
    threadgroup float sh_kl[256u * 4u];

    uint i = tg_id * 256u + ltid;
    Ds k_ch[4];
    for (uint c = 0u; c < 4u; c++) {
        k_ch[c] = Ds{0.0f, 0.0f};
    }
    if (i < iu.natom) {
        Atom a = atoms[i];
        float3 xh = float3(a.hi);
        float3 xl = float3(a.lo);
        Ds3 x_cur = Ds3{Ds{xh.x, xl.x}, Ds{xh.y, xl.y}, Ds{xh.z, xl.z}};
        Ds3 v_cur = load_f4_ds3(v_hi, v_lo, i);
        AtomMeta m = atom_meta[i];
        Ds mass = Ds{m.mass_hi, m.mass_lo};
        Ds v2 = ds3_dot(v_cur, v_cur);
        Ds k = ds_mul(ds_mul(Ds{0.5f, 0.0f}, mass), v2);
        Ds ekinmax = Ds{iu.ekinmax_hi, iu.ekinmax_lo};
        if (!ds3_isfinite(x_cur) || !ds3_isfinite(v_cur) || !ds_isfinite(k) || ds_gt(k, ekinmax)) {
            atomic_fetch_or_explicit(batch_error_flag, 8u, memory_order_relaxed);
        } else {
            uint is_solvent = m.group_flags & 1u;
            uint is_excl = (m.group_flags >> 1u) & 1u;
            uint ch = (is_excl << 1u) | is_solvent;
            k_ch[ch] = k;
        }
    }
    for (uint c = 0u; c < 4u; c++) {
        sh_kh[4u * ltid + c] = k_ch[c].hi;
        sh_kl[4u * ltid + c] = k_ch[c].lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (ltid < stride) {
            uint a = 4u * ltid;
            uint b = 4u * (ltid + stride);
            for (uint c = 0u; c < 4u; c++) {
                Ds s = ds_add(Ds{sh_kh[a + c], sh_kl[a + c]}, Ds{sh_kh[b + c], sh_kl[b + c]});
                sh_kh[a + c] = s.hi;
                sh_kl[a + c] = s.lo;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid < 4u) {
        device float *dst = ke_tg + 8u * tg_id;
        dst[2u * ltid] = sh_kh[ltid];
        dst[2u * ltid + 1u] = sh_kl[ltid];
    }
}

static inline Ds ds_sqrt_checked(Ds arg, thread bool &ok) {
    arg = two_sum(arg.hi, arg.lo);
    if (!ds_isfinite(arg) || arg.hi < 0.0f) {
        ok = false;
        return Ds{0.0f, 0.0f};
    }
    return ds_sqrt(arg);
}

// Phase 7: deterministic 32-lane SIMD kinetic-energy reduction, Berendsen thermostat
// update, `r_eff` update for step `s + 1`, and per-step `step_temps[step_idx]` write.
static inline Ds simd_sum_ds(Ds v) {
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float o_hi = simd_shuffle_down(v.hi, off);
        float o_lo = simd_shuffle_down(v.lo, off);
        v = ds_add(v, Ds{o_hi, o_lo});
    }
    return v;
}

kernel void temp_update(const device float *ke_tg [[buffer(0)]],
                        const device float2 *grms_tg [[buffer(1)]],
                        device GpuThermoState *thermo [[buffer(2)]],
                        device GpuStepTemp *step_temps [[buffer(3)]],
                        device atomic_uint *batch_error_flag [[buffer(4)]],
                        constant IntegratorUniforms &iu [[buffer(5)]],
                        constant StepIntUniform &su [[buffer(6)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    Ds ch0 = Ds{0.0f, 0.0f};
    Ds ch1 = Ds{0.0f, 0.0f};
    Ds ch2 = Ds{0.0f, 0.0f};
    Ds ch3 = Ds{0.0f, 0.0f};
    Ds grms_sq = Ds{0.0f, 0.0f};
    for (uint tg = tid; tg < iu.n_tg; tg += 32u) {
        const device float *p = ke_tg + 8u * tg;
        ch0 = ds_add(ch0, Ds{p[0], p[1]});
        ch1 = ds_add(ch1, Ds{p[2], p[3]});
        ch2 = ds_add(ch2, Ds{p[4], p[5]});
        ch3 = ds_add(ch3, Ds{p[6], p[7]});
        if (su.want_grms != 0u) {
            float2 g = grms_tg[tg];
            grms_sq = ds_add(grms_sq, Ds{g.x, g.y});
        }
    }
    Ds ke_sol_free = simd_sum_ds(ch0);
    Ds ke_wat_free = simd_sum_ds(ch1);
    Ds ke_sol_excl = simd_sum_ds(ch2);
    Ds ke_wat_excl = simd_sum_ds(ch3);
    if (su.want_grms != 0u) {
        grms_sq = simd_sum_ds(grms_sq);
    }
    if (tid != 0u) {
        return;
    }
    Ds kinetic_free = ds_add(ke_wat_free, ke_sol_free);
    Ds kinetic = ds_add(ds_add(ke_sol_free, ke_sol_excl), ds_add(ke_wat_free, ke_wat_excl));

    Ds zero = Ds{0.0f, 0.0f};
    Ds one = Ds{1.0f, 0.0f};
    Ds two = Ds{2.0f, 0.0f};
    Ds boltz = Ds{iu.boltz, 0.0f};

    Ds tfree = ds_div(ds_mul(two, kinetic_free), ds_mul(boltz, Ds{iu.ndegfree, 0.0f}));
    Ds temp = ds_div(ds_mul(two, kinetic), ds_mul(boltz, Ds{iu.ndegf, 0.0f}));
    Ds tfs = ke_sol_free;
    Ds tfw = ke_wat_free;
    if (iu.detail_temps != 0u) {
        tfs = ds_div(ds_mul(two, ke_sol_free), ds_mul(boltz, Ds{iu.ndegfree_solute, 0.0f}));
        tfw = ds_div(ds_mul(two, ke_wat_free), ds_mul(boltz, Ds{iu.ndegfree_solvent, 0.0f}));
    }

    GpuThermoState th = thermo[0];
    Ds tsu = Ds{th.tscale_solute_hi, th.tscale_solute_lo};
    Ds tsw = Ds{th.tscale_solvent_hi, th.tscale_solvent_lo};
    Ds ratio = Ds{iu.ratio_hi, iu.ratio_lo};
    Ds temp0 = Ds{iu.temp0_hi, iu.temp0_lo};
    bool ok = true;
    if (iu.separate_scaling != 0u) {
        if (tfw.hi != 0.0f || tfw.lo != 0.0f) {
            tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, ds_sub(ds_div(temp0, tfw), one))), ok);
        } else if (su.step_idx != 0xffffffffu) {
            tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsw)), ok);
        }
        if (tfs.hi != 0.0f || tfs.lo != 0.0f) {
            tsu = ds_sqrt_checked(ds_add(one, ds_mul(ratio, ds_sub(ds_div(temp0, tfs), one))), ok);
        } else if (su.step_idx != 0xffffffffu) {
            tsu = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsu)), ok);
        }
    } else {
        if (tfree.hi != 0.0f || tfree.lo != 0.0f) {
            tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, ds_sub(ds_div(temp0, tfree), one))), ok);
        } else if (su.step_idx != 0xffffffffu) {
            tsw = ds_sqrt_checked(ds_add(one, ds_mul(ratio, tsw)), ok);
        }
        tsu = tsw;
    }

    Ds texcl = zero;
    Ds tscale_excl = one;
    if (iu.has_excl_dof != 0u) {
        texcl = ds_div(ds_mul(two, ds_add(ke_sol_excl, ke_wat_excl)),
                       ds_mul(boltz, Ds{iu.ndeg_excl, 0.0f}));
        if (iu.excl_thermo_separate != 0u && ds_gt(texcl, zero)) {
            tscale_excl = ds_sqrt_checked(
                ds_add(one, ds_mul(ratio, ds_sub(ds_div(temp0, texcl), one))), ok);
        }
    }

    Ds r_eff = Ds{iu.rwat_hi, iu.rwat_lo};
    if (iu.has_fk_wsphere != 0u) {
        Ds shift = ds_sqrt_checked(
            ds_div(ds_mul(boltz, tfree), Ds{iu.fk_wsphere_hi, iu.fk_wsphere_lo}), ok);
        r_eff = ds_sub(r_eff, shift);
    }

    if (!ok || !ds_isfinite(temp) || !ds_isfinite(tfree) || !ds_isfinite(tfs) || !ds_isfinite(tfw)
        || !ds_isfinite(kinetic) || !ds_isfinite(kinetic_free) || !ds_isfinite(texcl)
        || !ds_isfinite(tsu) || !ds_isfinite(tsw) || !ds_isfinite(tscale_excl)
        || !ds_isfinite(r_eff) || !ds_isfinite(grms_sq)) {
        atomic_fetch_or_explicit(batch_error_flag, 8u, memory_order_relaxed);
    }

    thermo[0].tscale_solute_hi = tsu.hi;
    thermo[0].tscale_solute_lo = tsu.lo;
    thermo[0].tscale_solvent_hi = tsw.hi;
    thermo[0].tscale_solvent_lo = tsw.lo;
    thermo[0].tscale_excl_hi = tscale_excl.hi;
    thermo[0].tscale_excl_lo = tscale_excl.lo;
    thermo[0].last_tfree_hi = tfree.hi;
    thermo[0].last_tfree_lo = tfree.lo;
    thermo[0].r_eff_hi = r_eff.hi;
    thermo[0].r_eff_lo = r_eff.lo;

    if (su.step_idx != 0xffffffffu) {
        GpuStepTemp out;
        out.temp_hi = temp.hi;
        out.temp_lo = temp.lo;
        out.tfree_hi = tfree.hi;
        out.tfree_lo = tfree.lo;
        out.tfree_solute_hi = tfs.hi;
        out.tfree_solute_lo = tfs.lo;
        out.tfree_solvent_hi = tfw.hi;
        out.tfree_solvent_lo = tfw.lo;
        out.kinetic_hi = kinetic.hi;
        out.kinetic_lo = kinetic.lo;
        out.kinetic_free_hi = kinetic_free.hi;
        out.kinetic_free_lo = kinetic_free.lo;
        out.texcl_hi = texcl.hi;
        out.texcl_lo = texcl.lo;
        out.tscale_solute_hi = tsu.hi;
        out.tscale_solute_lo = tsu.lo;
        out.tscale_solvent_hi = tsw.hi;
        out.tscale_solvent_lo = tsw.lo;
        out.grms_sq_hi = grms_sq.hi;
        out.grms_sq_lo = grms_sq.lo;
        step_temps[su.step_idx] = out;
    }
}
