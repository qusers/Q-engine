import sys
root = sys.argv[1]
p = root + '/crates/rustfep/src/md/mod.rs'
s = open(p).read()
a = "bonded.qgpu_singularity = fep.is_some_and(|f| f.softcore_method.nonlinear());"
b = "let branch = fep.is_some_and(|f| f.softcore_method.nonlinear());"
assert a in s and b in s
s = s.replace(a, a[:-1] + ' || std::env::var_os("DIAG_SING").is_some();')
s = s.replace(b, b[:-1] + ' || std::env::var_os("DIAG_SING").is_some();')
open(p, 'w').write(s)
p = root + '/crates/rustfep/src/bonded.rs'
s = open(p).read()
old = """            let scp_force = scp;
            let limit = if self.qgpu_singularity {"""
assert old in s
new = """            let scp_force = scp;
            if std::env::var_os("DIAG_ANGLES").is_some() && scp.abs() > 0.999 {
                eprintln!("DIAG angle {} {} {} cos {:.9} ang0 {:.4} fk {}", a.i + 1, a.j + 1, a.k + 1, scp, p.ang0.to_degrees(), p.fk);
            }
            let limit = if self.qgpu_singularity {"""
s = s.replace(old, new)
open(p, 'w').write(s)
