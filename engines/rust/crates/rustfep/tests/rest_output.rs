//! REST2 energy output and sampling (docs/qgpu-rest-output.md).

use rustfep::energy_file::{put_ene, q_state_energies, read_frames};
use rustfep::energy_table;
use rustfep::md::{Energies, RestScale, System, Temperatures};
use rustfep::prestrain::RestraintEnergies;
use rustfep::qdyn::{self, Loaded, Outputs, Start};
use rustfep::qnonbonded::QEnergies;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} != {b}");
}

#[test]
fn state_records_use_the_source_scale_once() {
    let lambdas = [0.6, 0.4];
    let e = Energies {
        rest_scale: RestScale::new(0.49),
        q_bonded: vec![[1., 2., 3., 4.], [5., 6., 7., 8.]],
        q: vec![
            QEnergies {
                qq_el: -4.,
                qq_vdw: 9.,
                qp_el: 8.,
                qp_vdw: -2.,
            },
            QEnergies {
                qq_el: 11.,
                qq_vdw: -3.,
                qp_el: 2.,
                qp_vdw: 7.,
            },
        ],
        qw: vec![(-1., 2.), (4., -8.)],
        restraints: RestraintEnergies {
            protein: 1.25,
            states: vec![2.5, 0.25],
        },
        born: vec![3.25, -5.],
        rest_tor: 10.,
        torsion: 4.9,
        ..Energies::default()
    };
    let eq = q_state_energies(&e, &lambdas);
    let mut bytes = vec![];
    put_ene(&mut bytes, &eq, &[]).unwrap();
    assert_eq!(read_frames(&bytes, 2, 0).unwrap()[0].states, eq);
    let table = energy_table::Frame::new(1, 0.0, &lambdas, &e, &eq, &Temperatures::default());
    let mut potential = 4.9 + 1.25;
    for (s, st) in eq.iter().enumerate() {
        let [bond, angle, tor, imp] = e.q_bonded[s];
        assert_eq!(st.q, [bond, angle, tor * 0.49, imp]);
        assert_eq!(st.restraint, e.restraints.states[s]);
        let p = e.q[s];
        assert_eq!(st.qq, (0.49 * p.qq_el, 0.49 * p.qq_vdw));
        assert_eq!(st.qp, (0.7 * p.qp_el, 0.7 * p.qp_vdw));
        assert_eq!(st.qw, (0.7 * e.qw[s].0, 0.7 * e.qw[s].1));
        near(st.qx.0, st.qq.0 + st.qp.0 + st.qw.0);
        near(st.qx.1, st.qq.1 + st.qp.1 + st.qw.1);
        near(
            st.total,
            st.q.iter().sum::<f64>() + st.qx.0 + st.qx.1 + st.restraint + e.born[s],
        );
        assert_eq!(st.total, e.state_energy(s, e.rest_scale));
        assert_eq!(table.q[s][0], st.total);
        potential += st.lambda * st.total;
    }
    near(e.totals(&lambdas).potential, potential);
    near(table.energy_and_temperature[1], potential);
}

#[test]
fn unit_scale_keeps_q_addition_order() {
    let e = Energies {
        q: vec![QEnergies {
            qq_el: 1e20,
            qp_el: -1e20,
            ..QEnergies::default()
        }],
        qw: vec![(1., -0.)],
        ..Energies::default()
    };
    let eq = q_state_energies(&e, &[1.]);
    assert_eq!(eq[0].total, 1.);
    assert_eq!(eq[0].qw.1.to_bits(), (-0.0f64).to_bits());
    assert_eq!(e.state_energy(0, e.rest_scale), 1.);
    assert_eq!(e.totals(&[1.]).potential, 1.);
}

// Q ebb00769, same inputs as energy_file_oracle; short linear window.
fn window() -> (input::QdynInput, Loaded) {
    let text = |p| std::fs::read_to_string(fixture(p)).unwrap();
    let top = topology::read(&fixture("benzene_arithmetic_synthetic.top")).unwrap();
    let fep = fep::load(&text("fep/benzene_fep_arithmetic_synthetic.fep"), &top).unwrap();
    let data: serde_json::Value =
        serde_json::from_str(&text("windows/benzene_fep_arithmetic_synthetic.json")).unwrap();
    let mut inp = input::parse(data["input"].as_str().unwrap()).unwrap();
    inp.nsteps = 3;
    inp.iene_cycle = 1;
    inp.lambdas = vec![0.6, 0.4];
    inp.rest_scale = Some(0.64);
    inp.foreign_lambdas = vec![0.4, 0.7];
    inp.foreign_rest = vec![0.64, 0.64];
    (
        inp,
        Loaded {
            top,
            fep: Some(fep),
        },
    )
}

#[test]
fn programmatic_input_checks() {
    let (mut inp, loaded) = window();
    let rejected =
        |i: &input::QdynInput| System::try_new(&loaded.top, loaded.fep.as_ref(), i).is_err();
    for bad in [f64::NAN, f64::INFINITY, -0.01, 1.1, 0.4] {
        inp.foreign_lambdas[1] = bad;
        assert!(rejected(&inp));
    }
    inp.foreign_lambdas[1] = 0.7;
    for bad in [vec![1.], vec![1., 0.], vec![1., f64::NAN]] {
        inp.foreign_rest = bad;
        assert!(rejected(&inp));
    }
    inp.foreign_lambdas.clear();
    inp.foreign_rest.clear();
    inp.lambdas.clear();
    inp.fep_file.clear();
    assert!(System::try_new(&loaded.top, None, &inp).is_err());
    inp.rest_scale = Some(1.0);
    assert!(System::try_new(&loaded.top, None, &inp).is_ok());
}

#[test]
fn disabled_energy_cycle_only_evaluates_explicit_foreign_work() {
    let (mut inp, loaded) = window();
    for cycle in [0, -999_999_999] {
        inp.iene_cycle = cycle;
        let mut sys = System::try_new(&loaded.top, loaded.fep.as_ref(), &inp).unwrap();
        let mut x = loaded.top.xtop.clone();
        let mut v = vec![0.; x.len()];
        for step in 0..3 {
            let (e, _) = sys.step(step, &mut x, &mut v).unwrap();
            assert!(e.foreign.is_none());
        }
        let fin = qdyn::run_loaded(
            &inp,
            &loaded,
            Start::Topology,
            &Outputs::default(),
            |_| panic!("spurious energy frame"),
            &mut vec![],
        )
        .unwrap();
        let work = fin.energies.foreign.unwrap().work;
        near(work[0], 0.0);
        near(work[1], 0.3 * (fin.q[1].total - fin.q[0].total));
    }
}

#[test]
fn volume_step_logs_and_works_use_one_force_call() {
    let (mut inp, mut loaded) = window();
    inp.periodic = true;
    inp.constant_pressure = true;
    inp.max_vol_displ = Some(10.);
    inp.ivolume_cycle = Some(1);
    loaded.top.boundary = topology::Boundary::Periodic {
        boxlength: [240.; 3],
        boxcenter: [0.; 3],
    };
    let mut log = vec![];
    let mut rows = vec![];
    let outputs = Outputs {
        energy: Some("not-written.en".into()),
        ..Outputs::default()
    };
    let fin = qdyn::run_loaded(
        &inp,
        &loaded,
        Start::Topology,
        &outputs,
        |f| rows.push(qdyn::table_frame(&inp, &f)),
        &mut log,
    )
    .unwrap();
    assert_eq!(fin.summary.volume_moves.len(), 2);
    assert_eq!(rows.len(), 2);
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("Linear FEP:") && !log.contains("Nonlinear soft-core:"));
    for row in rows {
        let work = row.foreign.unwrap().work;
        near(work[1], 0.3 * (row.q[1][0] - row.q[0][0]));
        for (s, q) in row.q.iter().enumerate() {
            near(q[0], q[1..8].iter().sum());
            let line = std::iter::once(&row.lambdas[s])
                .chain(&q[..8])
                .map(|v| format!("{v:.6}"))
                .collect::<Vec<_>>()
                .join("\t");
            assert!(log.lines().any(|l| l == line), "{line}");
        }
    }
}
