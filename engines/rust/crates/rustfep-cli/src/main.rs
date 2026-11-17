//! rustFEP command-line entry point (placeholder until the readers land).

fn main() {
    println!(
        "rustfep {} (Q reference {})",
        env!("CARGO_PKG_VERSION"),
        rustfep::Q_REVISION
    );
}
