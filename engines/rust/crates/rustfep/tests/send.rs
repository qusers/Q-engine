//! The library's threading contract does not depend on the `metal`
//! feature: a `System` can be moved to another thread in every build
//! (review of the metal branch, finding 8).

fn require_send<T: Send>() {}

#[test]
fn system_is_send_in_every_build() {
    require_send::<rustfep::md::System>();
}
