//! CPU-only assertions for the guided CFG combine shared by the t2i and
//! edit job routes. The synthetic job fixtures use zero-weight dummy DiT
//! tensors, so a CFG-vs-scale-1.0 pixel diff there is vacuous; these pin the
//! arithmetic itself (swapped sign or wrong scale fails here).

use kokorin_jobs::step::guided_velocity;

#[test]
fn guided_velocity_matches_reference_values() {
    let vp = [2.0, -1.0, 0.5];
    let vn = [1.0, 2.0, -0.5];
    // vn + scale * (vp - vn)
    assert_eq!(guided_velocity(&vp, &vn, 4.0), vec![5.0, -10.0, 3.5]);
    assert_eq!(guided_velocity(&vp, &vn, 2.0), vec![3.0, -4.0, 1.5]);
    assert_eq!(guided_velocity(&vp, &vn, 1.0), vp.to_vec());
}
