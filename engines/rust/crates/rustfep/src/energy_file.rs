//! Q's energy file (`nrgy.f90`: `put_ene`, `get_ene`), Q main `ebb00769`.
//!
//! The file is gfortran unformatted sequential: every record is framed by
//! its length as a little-endian `int32`. Each frame has one record per
//! state, `i` (`int32`) followed by `q_energies` (15 binary64 values in
//! the order of [`QStateEnergies::values`]), then one record with the
//! off-diagonal elements (`int32 i, j`, binary64 `Hij, rkl`), empty without
//! EVB couplings. qdyn writes a frame after the leap-frog update of every
//! step with `mod(istep, energy) == 0` and `istep > 0`, from the `EQ` of
//! that step's `pot_energy`.

use crate::md::Energies;
use std::io::{self, Write};

/// One state's `q_energies` (Q's `EQ(istate)`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QStateEnergies {
    pub lambda: f64,
    pub total: f64,
    /// `q%bond, q%angle, q%torsion, q%improper`.
    pub q: [f64; 4],
    pub qx: (f64, f64),
    pub qq: (f64, f64),
    pub qp: (f64, f64),
    pub qw: (f64, f64),
    pub restraint: f64,
}

impl QStateEnergies {
    /// The 15 values in Q's `sequence` layout.
    pub fn values(&self) -> [f64; 15] {
        [
            self.lambda,
            self.total,
            self.q[0],
            self.q[1],
            self.q[2],
            self.q[3],
            self.qx.0,
            self.qx.1,
            self.qq.0,
            self.qq.1,
            self.qp.0,
            self.qp.1,
            self.qw.0,
            self.qw.1,
            self.restraint,
        ]
    }

    pub fn from_values(v: &[f64; 15]) -> QStateEnergies {
        QStateEnergies {
            lambda: v[0],
            total: v[1],
            q: [v[2], v[3], v[4], v[5]],
            qx: (v[6], v[7]),
            qq: (v[8], v[9]),
            qp: (v[10], v[11]),
            qw: (v[12], v[13]),
            restraint: v[14],
        }
    }
}

/// One off-diagonal element (`offdiag_save`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OffDiagonal {
    pub i: i32,
    pub j: i32,
    pub hij: f64,
    pub rkl: f64,
}

/// `pot_energy`'s q-atom summary: `EQ` per state, unweighted by λ but
/// at the source REST2 scale. The raw terms in `e` stay available for
/// recombination at foreign scales.
pub fn q_state_energies(e: &Energies, lambdas: &[f64]) -> Vec<QStateEnergies> {
    lambdas
        .iter()
        .enumerate()
        .map(|(s, &lambda)| {
            let mut q = e.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
            let pair = e.q.get(s).copied().unwrap_or_default();
            let mut qq = (pair.qq_el, pair.qq_vdw);
            let mut qp = (pair.qp_el, pair.qp_vdw);
            let mut qw = e.qw.get(s).copied().unwrap_or((0.0, 0.0));
            let restraint = e.restraints.states.get(s).copied().unwrap_or(0.0);
            let r = e.rest_scale;
            let qx = r.qx(pair, qw);
            if r.is_scaled() {
                q[2] *= r.full;
                qq = (r.full * qq.0, r.full * qq.1);
                qp = (r.half * qp.0, r.half * qp.1);
                qw = (r.half * qw.0, r.half * qw.1);
            }
            let mut total = q[0] + q[1] + q[2] + q[3] + qx.0 + qx.1 + restraint;
            if let Some(b) = e.born.get(s) {
                total += b;
            }
            QStateEnergies {
                lambda,
                total,
                q,
                qx,
                qq,
                qp,
                qw,
                restraint,
            }
        })
        .collect()
}

fn record(out: &mut impl Write, body: &[u8]) -> io::Result<()> {
    let n = i32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "record too long"))?;
    out.write_all(&n.to_le_bytes())?;
    out.write_all(body)?;
    out.write_all(&n.to_le_bytes())
}

/// `put_ene`: one frame.
pub fn put_ene(
    out: &mut impl Write,
    eq: &[QStateEnergies],
    offd: &[OffDiagonal],
) -> io::Result<()> {
    for (i, s) in eq.iter().enumerate() {
        let mut body = Vec::with_capacity(4 + 15 * 8);
        body.extend_from_slice(&(i as i32 + 1).to_le_bytes());
        for v in s.values() {
            body.extend_from_slice(&v.to_le_bytes());
        }
        record(out, &body)?;
    }
    let mut body = Vec::with_capacity(24 * offd.len());
    for o in offd {
        body.extend_from_slice(&o.i.to_le_bytes());
        body.extend_from_slice(&o.j.to_le_bytes());
        body.extend_from_slice(&o.hij.to_le_bytes());
        body.extend_from_slice(&o.rkl.to_le_bytes());
    }
    record(out, &body)
}

/// One frame of an energy file.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub states: Vec<QStateEnergies>,
    pub offd: Vec<OffDiagonal>,
}

/// Reads every complete frame of an energy file with `nstates` states and
/// `noffd` off-diagonal elements, as qfep's `get_ene` loop does. A
/// trailing incomplete frame ends the file.
pub fn read_frames(data: &[u8], nstates: usize, noffd: usize) -> Result<Vec<Frame>, String> {
    let mut pos = 0;
    let mut next = || -> Option<&[u8]> {
        let head = data.get(pos..pos + 4)?;
        let n = i32::from_le_bytes(head.try_into().ok()?);
        let n = usize::try_from(n).ok()?;
        let body = data.get(pos + 4..pos + 4 + n)?;
        let tail = data.get(pos + 4 + n..pos + 8 + n)?;
        if tail != head {
            return None;
        }
        pos += 8 + n;
        Some(body)
    };
    let f64_at = |b: &[u8], k: usize| f64::from_le_bytes(b[k..k + 8].try_into().unwrap());
    let i32_at = |b: &[u8], k: usize| i32::from_le_bytes(b[k..k + 4].try_into().unwrap());
    let mut frames = Vec::new();
    'frames: loop {
        let mut states = Vec::with_capacity(nstates);
        for _ in 0..nstates {
            let Some(b) = next() else { break 'frames };
            if b.len() < 4 + 15 * 8 {
                return Err(format!("short state record ({} bytes)", b.len()));
            }
            let mut v = [0.0; 15];
            for (k, x) in v.iter_mut().enumerate() {
                *x = f64_at(b, 4 + 8 * k);
            }
            states.push(QStateEnergies::from_values(&v));
        }
        let Some(b) = next() else { break };
        if b.len() < 24 * noffd {
            return Err(format!("short off-diagonal record ({} bytes)", b.len()));
        }
        let offd = (0..noffd)
            .map(|k| OffDiagonal {
                i: i32_at(b, 24 * k),
                j: i32_at(b, 24 * k + 4),
                hij: f64_at(b, 24 * k + 8),
                rkl: f64_at(b, 24 * k + 16),
            })
            .collect();
        frames.push(Frame { states, offd });
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let s = QStateEnergies {
            lambda: 0.25,
            total: -3.5,
            qw: (1.0, 2.0),
            ..Default::default()
        };
        let o = OffDiagonal {
            i: 1,
            j: 2,
            hij: 3.0,
            rkl: 4.0,
        };
        let mut buf = Vec::new();
        put_ene(&mut buf, &[s, s], &[o]).unwrap();
        put_ene(&mut buf, &[s, s], &[o]).unwrap();
        assert_eq!(buf.len(), 2 * (2 * (8 + 124) + 8 + 24));
        let frames = read_frames(&buf, 2, 1).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].states[1], s);
        assert_eq!(frames[0].offd, vec![o]);
    }
}
