//! Q restart files (`md.f90::write_xfin`, `prep_coord`, `wat_shells`).
//!
//! These are gfortran unformatted sequential files: each record is framed by
//! a 4-byte little-endian length before and after it. Q writes, in order:
//! 1. `nat3, x(1:nat3)` (`integer(4)`, `real(8)`);
//! 2. `nat3, v(1:nat3)`;
//! 3. for a sphere with water-polarisation restraints,
//!    `nwpolr_shell, theta_corr(:)` (default `REAL`);
//! 4. for a periodic box, `boxlength(3)` and then `boxcenter(3)`
//!    (`real(8)`, one record each).
//!
//! When Q reads a restart file, the atom count must match the topology. A
//! record may be longer than what is read from it. The polarisation record
//! is used only if its shell count equals the current one; otherwise the
//! running averages start from zero.

use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub struct RestartError(pub String);

impl fmt::Display for RestartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid restart file: {}", self.0)
    }
}

impl std::error::Error for RestartError {}

type R<T> = Result<T, RestartError>;

fn err<T>(m: impl Into<String>) -> R<T> {
    Err(RestartError(m.into()))
}

/// Split gfortran unformatted sequential data into record bodies.
pub fn records(data: &[u8]) -> R<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let marker = |at: usize| -> R<i32> {
            let b = data
                .get(at..at + 4)
                .ok_or_else(|| RestartError("truncated record marker".into()))?;
            Ok(i32::from_le_bytes(b.try_into().unwrap()))
        };
        let n = marker(pos)?;
        if n < 0 {
            return err("subrecords (records over 2 GiB) are not supported");
        }
        let n = n as usize;
        let body = data
            .get(pos + 4..pos + 4 + n)
            .ok_or_else(|| RestartError("truncated record".into()))?;
        if marker(pos + 4 + n)? as usize != n {
            return err("record length markers disagree");
        }
        out.push(body);
        pos += n + 8;
    }
    Ok(out)
}

fn i32_at(body: &[u8], at: usize) -> R<i32> {
    body.get(at..at + 4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| RestartError("record too short".into()))
}

fn f64s(body: &[u8], at: usize, n: usize) -> R<Vec<f64>> {
    let bytes = body
        .get(at..at + 8 * n)
        .ok_or_else(|| RestartError("record too short".into()))?;
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect())
}

/// State read from a restart file as `prep_coord` and `wat_shells` do.
#[derive(Debug, Clone, PartialEq)]
pub struct Restart {
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    /// `(boxlength, boxcenter)` for a periodic system.
    pub periodic_box: Option<([f64; 3], [f64; 3])>,
    /// Records after the velocities in a sphere file (the polarisation
    /// record, if written), kept for [`Restart::theta_corr`].
    tail: Vec<Vec<u8>>,
}

impl Restart {
    /// Read a restart file for a system of `natom` atoms.
    pub fn read(data: &[u8], natom: usize, periodic: bool) -> R<Restart> {
        let recs = records(data)?;
        if recs.len() < 2 {
            return err("missing coordinate or velocity record");
        }
        let nat3 = i32_at(recs[0], 0)?;
        if nat3 != 3 * natom as i32 {
            return err(format!(
                "{} atoms in restart file, {natom} in topology",
                nat3 / 3
            ));
        }
        let n = 3 * natom;
        let x = f64s(recs[0], 4, n)?;
        let v = f64s(recs[1], 4, n)?;
        let mut rest: Vec<&[u8]> = recs[2..].to_vec();
        let periodic_box = if periodic {
            // A sphere-style polarisation record is never written for a box.
            if rest.len() < 2 {
                return err("missing box records");
            }
            let l = f64s(rest[0], 0, 3)?;
            let c = f64s(rest[1], 0, 3)?;
            rest.drain(..2);
            Some(([l[0], l[1], l[2]], [c[0], c[1], c[2]]))
        } else {
            None
        };
        Ok(Restart {
            x,
            v,
            periodic_box,
            tail: rest.iter().map(|r| r.to_vec()).collect(),
        })
    }

    /// `wat_shells`: the stored polarisation averages if the file has them
    /// for exactly `nshell` shells, `None` otherwise (Q then starts from 0).
    pub fn theta_corr(&self, nshell: usize) -> R<Option<Vec<f32>>> {
        let Some(rec) = self.tail.first() else {
            return Ok(None);
        };
        if i32_at(rec, 0)? != nshell as i32 {
            return Ok(None);
        }
        let bytes = rec
            .get(4..4 + 4 * nshell)
            .ok_or_else(|| RestartError("polarisation record too short".into()))?;
        Ok(Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        ))
    }
}

fn record(out: &mut Vec<u8>, body: &[u8]) {
    let n = (body.len() as i32).to_le_bytes();
    out.extend_from_slice(&n);
    out.extend_from_slice(body);
    out.extend_from_slice(&n);
}

/// `write_xfin`: the bytes of a Q restart file.
pub fn write(
    x: &[f64],
    v: &[f64],
    theta_corr: Option<&[f32]>,
    periodic_box: Option<([f64; 3], [f64; 3])>,
) -> Vec<u8> {
    let mut out = Vec::new();
    for a in [x, v] {
        let mut body = (a.len() as i32).to_le_bytes().to_vec();
        a.iter()
            .for_each(|c| body.extend_from_slice(&c.to_le_bytes()));
        record(&mut out, &body);
    }
    if let Some(theta) = theta_corr {
        let mut body = (theta.len() as i32).to_le_bytes().to_vec();
        theta
            .iter()
            .for_each(|c| body.extend_from_slice(&c.to_le_bytes()));
        record(&mut out, &body);
    }
    if let Some((l, c)) = periodic_box {
        for a in [l, c] {
            let body: Vec<u8> = a.iter().flat_map(|c| c.to_le_bytes()).collect();
            record(&mut out, &body);
        }
    }
    out
}
