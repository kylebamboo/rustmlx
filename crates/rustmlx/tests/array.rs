#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Phase-1 exit tests: graph + dispatch + allocator + dual streams, bit-exact.

use reference::elementwise::{BinaryOp, binary};
use reference::rng::Rng;
use rustmlx::{Array, Device};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Build the same graph on each stream; both must give identical bits. Returns them.
fn on_both(build: impl Fn(Device) -> Array) -> Vec<f32> {
    let g = build(Device::Gpu).to_vec().unwrap();
    let c = build(Device::Cpu).to_vec().unwrap();
    assert_eq!(bits(&g), bits(&c), "GPU and CPU streams differ");
    g
}

/// Values that make summation order and the FTZ rules matter.
fn adversarial(r: &mut Rng, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match i % 6 {
            0 => r.uniform(-1e7, 1e7),
            1 => r.uniform(-1.0, 1.0),
            2 => f32::from_bits(r.next_u32() & 0x807f_ffff), // subnormal
            3 => f32::from_bits((r.next_u32() & 0x80ff_ffff) | 0x0080_0000), // tiny normal
            4 => r.uniform(-1e-3, 1e-3),
            _ => -r.uniform(0.0, 1e7),
        })
        .collect()
}

/// Independent oracle for broadcast binary ops: explicit index loops, no rustmlx code.
fn oracle_binary(op: BinaryOp, a: &[f32], ash: &[usize], b: &[f32], bsh: &[usize], out: &[usize]) -> Vec<f32> {
    let idx = |sh: &[usize], coord: &[usize]| -> usize {
        let lead = out.len() - sh.len();
        let mut off = 0;
        for d in 0..sh.len() {
            let c = if sh[d] == 1 { 0 } else { coord[lead + d] };
            off = off * sh[d] + c;
        }
        off
    };
    let n: usize = out.iter().product();
    (0..n)
        .map(|mut i| {
            let mut coord = vec![0; out.len()];
            for d in (0..out.len()).rev() {
                coord[d] = i % out[d];
                i /= out[d];
            }
            binary(op, a[idx(ash, &coord)], b[idx(bsh, &coord)])
        })
        .collect()
}

#[test]
fn add_then_sum_broadcast_and_noncontiguous() {
    // The Phase-1 exit test: (&a + &b).sum(-1), broadcast shapes, a non-contiguous.
    let mut r = Rng::new(1);
    let a_t = adversarial(&mut r, 300 * 7); // stored as [300, 7], used transposed as [7, 300]
    let b = adversarial(&mut r, 300); // [300] broadcast across rows
    let out = on_both(|d| {
        let a = Array::from_slice(&a_t, &[300, 7], d).unwrap().t();
        assert!(!a.is_row_major());
        let b = Array::from_slice(&b, &[300], d).unwrap();
        (&a + &b).sum(-1)
    });
    // Oracle: materialise a^T, add, then sum each row with the reference tree.
    let a_rows: Vec<f32> = (0..7).flat_map(|i| (0..300).map(move |j| (i, j))).map(|(i, j)| a_t[j * 7 + i]).collect();
    let summed = oracle_binary(BinaryOp::Add, &a_rows, &[7, 300], &b, &[300], &[7, 300]);
    let want: Vec<f32> = summed.chunks(300).map(reference::reduce::sum_row_f32).collect();
    assert_eq!(bits(&out), bits(&want));
}

#[test]
fn binary_ops_fuzz_random_shapes_and_broadcasts() {
    let mut r = Rng::new(2);
    for case in 0..200 {
        let ndim = 1 + (r.next_u32() % 4) as usize;
        let out: Vec<usize> = (0..ndim).map(|_| 1 + (r.next_u32() % 6) as usize).collect();
        // each input: random suffix of out, with random dims set to 1
        let mk = |r: &mut Rng| -> Vec<usize> {
            let drop = (r.next_u32() as usize) % (ndim + 1);
            out[drop..].iter().map(|&d| if r.next_u32().is_multiple_of(3) { 1 } else { d }).collect()
        };
        let (ash, bsh) = (mk(&mut r), mk(&mut r));
        let full: Vec<usize> = {
            // independent broadcast-shape oracle
            let n = ash.len().max(bsh.len());
            let pad = |s: &[usize]| [vec![1; n - s.len()], s.to_vec()].concat();
            pad(&ash).iter().zip(pad(&bsh)).map(|(&x, y)| x.max(y)).collect()
        };
        let a = adversarial(&mut r, ash.iter().product());
        let b = adversarial(&mut r, bsh.iter().product());
        let op = [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div][case % 4];
        let got = on_both(|d| Array::from_slice(&a, &ash, d).unwrap().binary(&Array::from_slice(&b, &bsh, d).unwrap(), op));
        let want = oracle_binary(op, &a, &ash, &b, &bsh, &full);
        assert_eq!(bits(&got), bits(&want), "case {case}: {op:?} {ash:?} {bsh:?}");
    }
}

#[test]
fn sum_over_every_axis_matches_reference() {
    let mut r = Rng::new(3);
    let shape = [5usize, 17, 300];
    let x = adversarial(&mut r, shape.iter().product());
    for axis in [-1isize, 0, 1, 2, -2] {
        let got = on_both(|d| Array::from_slice(&x, &shape, d).unwrap().sum(axis));
        let ax = if axis < 0 { (axis + 3) as usize } else { axis as usize };
        // oracle: gather each reduced fibre in order, reduce with the reference tree
        let others: Vec<usize> = (0..3).filter(|&d| d != ax).collect();
        let mut want = vec![];
        for i in 0..shape[others[0]] {
            for j in 0..shape[others[1]] {
                let fibre: Vec<f32> = (0..shape[ax])
                    .map(|k| {
                        let mut c = [0usize; 3];
                        c[others[0]] = i;
                        c[others[1]] = j;
                        c[ax] = k;
                        x[(c[0] * shape[1] + c[1]) * shape[2] + c[2]]
                    })
                    .collect();
                want.push(reference::reduce::sum_row_f32(&fibre));
            }
        }
        assert_eq!(bits(&got), bits(&want), "axis {axis}");
    }
}

#[test]
fn chained_graph_with_exp_and_shared_subexpressions() {
    let mut r = Rng::new(4);
    // small values: the graph subtracts the row sum (not the max), so keep exp in range
    let x: Vec<f32> = (0..64 * 128).map(|_| r.uniform(-0.3, 0.3)).collect();
    let w: Vec<f32> = (0..128).map(|_| r.uniform(-0.3, 0.3)).collect();
    let got = on_both(|d| {
        let x = Array::from_slice(&x, &[64, 128], d).unwrap();
        let w = Array::from_slice(&w, &[128], d).unwrap();
        let h = &x * &w; // shared subexpression used twice
        let e = (&h - &h.sum(-1).reshape(&[64, 1])).exp();
        &e / &e.sum(-1).reshape(&[64, 1]) // softmax-shaped graph (not the fused softmax op)
    });
    assert_eq!(got.len(), 64 * 128);
    assert!(got.iter().all(|v| v.is_finite()));
}

#[test]
fn mixed_device_graph() {
    // GPU -> CPU -> GPU in one graph: forces mid-eval flushes through unified memory.
    let mut r = Rng::new(5);
    let a = adversarial(&mut r, 4096);
    let b = adversarial(&mut r, 4096);
    let gpu = Device::Gpu;
    let mixed = {
        let x = Array::from_slice(&a, &[64, 64], gpu).unwrap() * Array::from_slice(&b, &[64, 64], gpu).unwrap();
        let xc = x.on(Device::Cpu);
        let y = &xc + &xc.t();
        y.on(gpu).sum(0).to_vec().unwrap()
    };
    let pure = {
        let cpu = Device::Cpu;
        let x = Array::from_slice(&a, &[64, 64], cpu).unwrap() * Array::from_slice(&b, &[64, 64], cpu).unwrap();
        (&x + &x.t()).sum(0).to_vec().unwrap()
    };
    assert_eq!(bits(&mixed), bits(&pure));
}

#[test]
fn zero_copy_input_and_edge_shapes() {
    let mut mem = kernels::metal::HostMem::zeroed(1000 * 4).unwrap();
    for (i, v) in mem.as_mut_slice::<f32>()[..1000].iter_mut().enumerate() {
        *v = i as f32 * 0.25 - 100.0;
    }
    let src: Vec<f32> = mem.as_slice::<f32>()[..1000].to_vec();
    let x = Array::from_host_mem(mem, &[10, 100], Device::Gpu).unwrap();
    let got = (&x + &Array::scalar(1.0, Device::Gpu).unwrap()).sum(-1).to_vec().unwrap();
    let want: Vec<f32> = src
        .chunks(100)
        .map(|row| reference::reduce::sum_row_f32(&row.iter().map(|&v| binary(BinaryOp::Add, v, 1.0)).collect::<Vec<_>>()))
        .collect();
    assert_eq!(bits(&got), bits(&want));

    // empty arrays, length-1 reductions, 0-d results
    let e = on_both(|d| (&Array::from_slice(&[], &[0, 3], d).unwrap() + &Array::from_slice(&[1.0, 2.0, 3.0], &[3], d).unwrap()).sum(-1));
    assert!(e.is_empty());
    let s = on_both(|d| Array::from_slice(&[2.5], &[1], d).unwrap().sum(-1));
    assert_eq!(s, vec![2.5]);
    let z = on_both(|d| Array::from_slice(&[], &[2, 0], d).unwrap().sum(-1));
    assert_eq!(bits(&z), bits(&[0.0, 0.0]));
}

#[test]
fn eval_is_idempotent_and_results_persist() {
    let a = Array::from_slice(&[1.0, 2.0, 3.0], &[3], Device::Gpu).unwrap();
    let c = (&a + &a).sum(-1);
    assert!(!c.is_evaluated());
    c.eval().unwrap();
    assert!(c.is_evaluated());
    assert_eq!(c.to_vec().unwrap(), vec![12.0]);
    assert_eq!(c.to_vec().unwrap(), vec![12.0]);
}

#[test]
fn errors_are_results_not_panics() {
    let g = Device::Gpu;
    let a = Array::from_slice(&[1.0, 2.0], &[2], g).unwrap();
    let b = Array::from_slice(&[1.0, 2.0, 3.0], &[3], g).unwrap();
    assert!(matches!(a.try_binary(&b, BinaryOp::Add), Err(rustmlx::Error::InvalidArgument(_))));
    assert!(a.try_binary(&a.on(Device::Cpu), BinaryOp::Add).is_err(), "mixed devices need .on()");
    assert!(a.try_sum(1).is_err());
    assert!(a.try_reshape(&[3]).is_err());
    assert!(a.try_transpose(&[0, 0]).is_err());
    assert!(Array::from_slice(&[1.0], &[2], g).is_err());
    assert!(Array::from_slice(&[0.0; 9], &[1; 9], g).is_err(), "rank > 8");
}
