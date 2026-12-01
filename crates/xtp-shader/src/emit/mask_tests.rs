//! Lane masks read as numbers (`lower/mask.rs`, `structure.rs`): the
//! console compiler's test for a value the whole wave holds, in console
//! wave64 mesh programs. Hand-assembled GFX10 code, as in the other tests
//! of this crate: what each target's translation calls or refuses, checked
//! by dxil.dll where it is installed.
//!
//! The test (`v_readfirstlane`, `v_cmp_eq`, `s_xor` with EXEC, `s_bcnt1`,
//! `s_cbranch_scc1` to the general path) stopped every such mesh program
//! as "a lane mask read as data": mesh programs read no mask as a number.
//! Its count's SCC is now "some lane differs", each lane's own bit, and on
//! a host without 64-lane waves its first-lane read is each lane's own
//! value where no group exchange can run.

use super::{HostShader, Target};
use crate::ShaderError;
use crate::native::{MeshIo, NativeProgram, StageIo};

const S_ENDPGM: u32 = 0xBF81_0000;
/// `exp prim, v9, off, off, off done`.
const EXP_PRIM: [u32; 2] = [0xF800_0941, 0x0000_0009];

const NVIDIA: Target = Target {
    lanes_min: 32,
    lanes_max: 32,
    stride_table: false,
};
const RDNA: Target = Target {
    lanes_min: 32,
    lanes_max: 64,
    stride_table: false,
};

/// The lanes below 40 of a console wave64 mesh group of 64 run the test on
/// their key, lane / 8 (the same in eight lanes at a time, so the wave's
/// lanes differ), then take the scalar path (key + 100 from the scalar) or
/// the general one (key + 100 per lane); `count` puts the count itself in
/// v9 on the scalar path instead.
fn uniform_test(count: bool) -> NativeProgram {
    let words = [
        0xD765_0000,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD766_0000,
        0x0002_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x7D88_00A8, // v_cmp_gt_u32 vcc, 40, v0
        0xBE8A_246A, // s_and_saveexec_b64 s[10:11], vcc
        0xBF88_000C, // s_cbranch_execz -> 76
        0x2C02_0083, // v_lshrrev_b32 v1, 3, v0
        0x7E00_0501, // v_readfirstlane_b32 s0, v1
        0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
        0x8982_7E6A, // s_xor_b64 s[2:3], vcc, exec
        0xBE84_1002, // s_bcnt1_i32_b64 s4, s[2:3]
        0xBF85_0004, // s_cbranch_scc1 -> 68
        0x8005_FF00,
        0x0000_0064, // s_add_u32 s5, s0, lit(100)
        if count {
            0x7E12_0204 // v_mov_b32 v9, s4
        } else {
            0x7E12_0205 // v_mov_b32 v9, s5
        },
        0xBF82_0002, // s_branch -> 76
        0x4A12_02FF,
        0x0000_0064, // 68: v_add_nc_u32 v9, lit(100), v1
        0x88FE_0A7E, // 76: s_or_b64 exec, exec, s[10:11]
    ];
    let mut code = words.to_vec();
    code.extend(EXP_PRIM);
    code.push(S_ENDPGM);
    NativeProgram {
        stage: crate::HwStage::Ms,
        wave64: true,
        float_mode: 0,
        vgprs: 24,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn empty() -> crate::Container<'static> {
    crate::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    }
}

/// `native` translated for `target`, and the `dx.op` operations its module
/// calls; checked by dxil.dll where it is.
fn translate(native: &NativeProgram, target: Target) -> Result<(HostShader, String), ShaderError> {
    let s = super::translate_program_for(&empty(), native, target).map_err(|(_, e)| e)?;
    let ops = super::last_module_summary();
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut s.dxil.clone())
            .unwrap_or_else(|e| panic!("validation: {e}\n{ops}"));
    }
    Ok((s, ops))
}

/// The hand-assembled program reads as written (a wrong word would test
/// another program).
#[test]
fn the_program_decodes_as_written() {
    let p = uniform_test(false);
    let text: Vec<String> = crate::gfx10::decode(&p.code)
        .unwrap()
        .iter()
        .map(|i| i.text(p.wave64))
        .collect();
    for (at, want) in [
        (2, "v_cmp_gt_u32 vcc, 40, v0"),
        (4, "s_cbranch_execz label_004C"),
        (5, "v_lshrrev_b32 v1, 3, v0"),
        (6, "v_readfirstlane_b32 s0, v1"),
        (7, "v_cmp_eq_u32 vcc, s0, v1"),
        (8, "s_xor_b64 s[2:3], vcc, exec"),
        (9, "s_bcnt1_i32_b64 s4, s[2:3]"),
        (10, "s_cbranch_scc1 label_0044"),
        (11, "s_add_u32 s5, s0, lit(0x00000064)"),
        (12, "v_mov_b32 v9, s5"),
        (13, "s_branch label_004C"),
        (14, "v_add_nc_u32 v9, lit(0x00000064), v1"),
        (15, "s_or_b64 exec, exec, s[10:11]"),
        (16, "exp prim, v9, off, off, off done"),
    ] {
        assert_eq!(text[at], want, "{text:#?}");
    }
}

/// The test translates for every host. Without 64-lane waves the
/// first-lane read is each lane's own value (lanes below 40 only reach it,
/// so no group exchange could run there): no wave operation, no barrier.
/// With them, the host wave's first lane as before.
#[test]
fn a_wave_uniform_test_translates_in_mesh_programs() {
    let p = uniform_test(false);
    let (_, ops) = translate(&p, NVIDIA).unwrap();
    assert!(!ops.contains("waveReadLaneFirst"), "{ops}");
    assert!(!ops.contains("barrier"), "{ops}");
    assert!(!ops.contains("waveActiveBallot"), "{ops}");
    for target in [RDNA, Target::ANY] {
        let (_, ops) = translate(&p, target).unwrap();
        assert!(!ops.contains("waveActiveBallot"), "{target:?}: {ops}");
    }
}

/// The count itself, read as a number inside a divergent branch, stays
/// refused: a mesh ballot cannot place group barriers where lanes diverge.
#[test]
fn the_count_read_as_a_number_stays_refused() {
    let p = uniform_test(true);
    for target in [NVIDIA, RDNA, Target::ANY] {
        match translate(&p, target) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(
                    what, "a numeric mesh mask defined where the group can diverge",
                    "{target:?}"
                )
            }
            Err(e) => panic!("{target:?}: {e}"),
            Ok((_, ops)) => panic!("{target:?}: translated: {ops}"),
        }
    }
}

fn pixel_container() -> Vec<u8> {
    use super::container::{SigElement, signature};
    let el = |name: &str, kind, row, usage| SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 4,
        usage,
        half: false,
    };
    let isg1 = signature(&[el("SV_Position", 3, 0, 0x3)], true);
    let osg1 = signature(&[el("SV_Target", 16, 0, 0xF)], false);
    crate::dxbc::build(&[(crate::FourCC::ISG1, &isg1), (crate::FourCC::OSG1, &osg1)])
}

fn pixel_program(words: &[u32], wave64: bool) -> NativeProgram {
    let mut code = words.to_vec();
    code.extend([0xF800_180F, 0x0404_0404, S_ENDPGM]);
    NativeProgram {
        stage: crate::HwStage::Ps,
        wave64,
        float_mode: 0xc0,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: (1 << 8) | (1 << 9),
            rsrc2: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn compute_program(words: &[u32], wave64: bool, threads: u32) -> NativeProgram {
    use crate::native::{ComputeIo, ResourceType, RootParam, RootType, UsedResource};
    let mut code = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    code.extend_from_slice(words);
    code.push(S_ENDPGM);
    NativeProgram {
        stage: crate::HwStage::Cs,
        wave64,
        float_mode: 0xc0,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [threads, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn translate_in(
    bytes: &[u8],
    native: &NativeProgram,
    target: Target,
) -> Result<(HostShader, String), ShaderError> {
    let c = crate::Container::parse(bytes).unwrap();
    let s = super::translate_program_for(&c, native, target).map_err(|(_, e)| e)?;
    let ops = super::last_module_summary();
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut s.dxil.clone())
            .unwrap_or_else(|e| panic!("validation: {e}\n{ops}"));
    }
    Ok((s, ops))
}

/// In pixel shaders, a constant lane mask that repeats every 4 bits tests only
/// the pixel's position in its 2x2 quad (`lane % 4`), which matches the console
/// on every host wave size. Non-quad-periodic constant masks stay refused.
#[test]
fn pixel_quad_periodic_constant_masks_translate_and_non_quad_refuses() {
    let bytes = pixel_container();
    // Wave32: s_and_b32 vcc_lo, exec_lo, 0x55555555; v_cndmask_b32 v4, 0, 1, vcc_lo
    let quad32 = pixel_program(
        &[
            0x876A_FF7E,
            0x5555_5555, // s_and_b32 vcc_lo, exec_lo, 0x55555555
            0x0208_0280, // v_cndmask_b32 v4, 0, v1, vcc_lo
        ],
        false,
    );
    // Wave64: two 32-bit moves building 0x3333_3333_3333_3333 in s[0:1].
    let quad64 = pixel_program(
        &[
            0xBE80_03FF,
            0x3333_3333, // s_mov_b32 s0, 0x33333333
            0xBE81_03FF,
            0x3333_3333, // s_mov_b32 s1, 0x33333333
            0x87EA_007E, // s_and_b64 vcc, exec, s[0:1]
            0x0208_0280, // v_cndmask_b32 v4, 0, v1, vcc
        ],
        true,
    );
    for (label, p) in [("wave32 quad", &quad32), ("wave64 quad", &quad64)] {
        for target in [NVIDIA, RDNA] {
            let (_, ops) = translate_in(&bytes, p, target).unwrap();
            assert!(
                ops.contains("waveGetLaneIndex"),
                "{label} {target:?}: {ops}"
            );
        }
    }
    // Non-quad-periodic: lane 0 only (1) in wave32, and all-but-lane-0 (-2) in wave64.
    let non_quad32 = pixel_program(
        &[
            0x876A_817E, // s_and_b32 vcc_lo, exec_lo, 1
            0x0208_0280, // v_cndmask_b32 v4, 0, v1, vcc_lo
        ],
        false,
    );
    let non_quad64 = pixel_program(
        &[
            0x87EA_C27E, // s_and_b64 vcc, exec, -2
            0x0208_0280, // v_cndmask_b32 v4, 0, v1, vcc
        ],
        true,
    );
    for (label, p) in [
        ("wave32 non-quad", &non_quad32),
        ("wave64 non-quad", &non_quad64),
    ] {
        match translate_in(&bytes, p, NVIDIA) {
            Err(ShaderError::Unsupported { what, .. }) => {
                assert_eq!(what, "a constant lane mask", "{label}")
            }
            other => panic!("{label}: expected constant lane mask refusal, got {other:?}"),
        }
    }
}

/// Reading SCC of a mask operation as data (`s_cselect_b32`, SCC joins across
/// a per-lane skip, and masks joined with numbers) translates and validates
/// across compute (32-lane and 64-lane hosts), pixel, and mesh stages.
#[test]
fn mask_scc_and_joins_translate_across_stages() {
    // Compute wave64: `s_and_b64` -> `s_cselect_b64` -> `s_orn2_b64` -> `s_cselect_b32`.
    let cs_scc = compute_program(
        &[
            0xD765_0001,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0xD766_0001,
            0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
            0x7D84_0200, // v_cmp_eq_u32 vcc, s0, v1
            0x8792_7E6A, // s_and_b64 s[18:19], vcc, exec
            0x8592_80C1, // s_cselect_b64 s[18:19], -1, 0
            0xBF09_8501, // s_cmp_ge_u32 s1, 5
            0x8594_80C1, // s_cselect_b64 s[20:21], -1, 0
            0x8B92_1214, // s_orn2_b64 s[18:19], s[20:21], s[18:19]
            0x8506_8081, // s_cselect_b32 s6, 1, 0
            0x7E04_0206, // v_mov_b32 v2, s6
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
        ],
        true,
        64,
    );
    // Compute wave32: SCC of `s_and_saveexec_b32` joined with a scalar compare
    // across a per-lane skip.
    let cs_scc_join = compute_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
            0xBE8D_3C6A, // s_and_saveexec_b32 s13, vcc_lo
            0xBF88_0001, // s_cbranch_execz -> join
            0xBF06_8701, // s_cmp_eq_u32 s1, 7
            0xBEFE_030D, // join: s_mov_b32 exec_lo, s13
            0xBF85_0002, // s_cbranch_scc1 -> seven
            0x7E0A_0281, // v_mov_b32 v5, 1
            0xBF82_0001, // s_branch -> store
            0x7E0A_0282, // seven: v_mov_b32 v5, 2
            0xE070_0000,
            0x8002_0500, // store: buffer_store_dword v5, off, s[8:11], 0
        ],
        false,
        32,
    );
    // Compute wave32: register holding a lane mask on one edge and a constant
    // number on the other, read as a number after the join.
    let cs_mask_join = compute_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
            0xBE94_036A, // s_mov_b32 s20, vcc_lo
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0xBF85_0001, // s_cbranch_scc1 -> use
            0xBE94_0385, // s_mov_b32 s20, 5
            0x7E00_0214, // use: v_mov_b32 v0, s20
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        ],
        false,
        32,
    );
    // Compute wave64: loop-carried mask join initialized to 0 before the loop,
    // updated from compares on the back edge (`derived_phis` + `mask_joins`),
    // then counted after the loop.
    let cs_loop_mask = compute_program(
        &[
            0xBE82_0300, // s_mov_b32 s2, s0
            0xBE90_0480, // s_mov_b64 s[16:17], 0
            0x7D84_0002, // loop: v_cmp_eq_u32 vcc, s2, v0
            0x8890_6A10, // s_or_b64 s[16:17], s[16:17], vcc
            0x8082_8102, // s_sub_u32 s2, s2, 1
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_FFFB, // s_cbranch_scc1 -> loop
            0xBE92_1010, // s_bcnt1_i32_b64 s18, s[16:17]
            0x7E00_0212, // v_mov_b32 v0, s18
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        ],
        true,
        64,
    );
    for (label, p) in [
        ("cs scc", &cs_scc),
        ("cs scc join", &cs_scc_join),
        ("cs mask join", &cs_mask_join),
        ("cs loop mask", &cs_loop_mask),
    ] {
        for target in [NVIDIA, RDNA] {
            translate(p, target).unwrap_or_else(|e| panic!("{label} {target:?}: {e}"));
        }
    }

    // Pixel wave64: `WaveActiveAnyTrue` via `s_and_b64` + `s_cselect_b32`.
    let bytes = pixel_container();
    let ps_scc = pixel_program(
        &[
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0x8782_7E6A, // s_and_b64 s[2:3], vcc, exec
            0x8504_8081, // s_cselect_b32 s4, 1, 0
            0x7E08_0204, // v_mov_b32 v4, s4
        ],
        true,
    );
    for target in [NVIDIA, RDNA] {
        let (_, ops) = translate_in(&bytes, &ps_scc, target).unwrap();
        assert!(ops.contains("waveAnyTrue"), "{target:?}: {ops}");
    }

    // Mesh wave64 at Level::Group: `s_and_b64` + `s_cselect_b32`.
    let mut ms_words = vec![
        0xD765_0000,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v0, -1, 0
        0xD766_0000,
        0x0002_00C1, // v_mbcnt_hi_u32_b32 v0, -1, v0
        0x7D88_00A2, // v_cmp_gt_u32 vcc, 34, v0
        0x8782_7E6A, // s_and_b64 s[2:3], vcc, exec
        0x8504_8081, // s_cselect_b32 s4, 1, 0
        0x7E12_0204, // v_mov_b32 v9, s4
    ];
    ms_words.extend(EXP_PRIM);
    ms_words.push(S_ENDPGM);
    let ms_scc = NativeProgram {
        stage: crate::HwStage::Ms,
        wave64: true,
        float_mode: 0,
        vgprs: 24,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
        code: ms_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    for target in [NVIDIA, RDNA] {
        let (_, ops) = translate(&ms_scc, target).unwrap();
        assert!(ops.contains("barrier"), "{target:?}: {ops}");
    }
}
