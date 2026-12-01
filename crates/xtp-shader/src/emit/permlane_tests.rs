//! Synthetic row permutations (`v_permlane16_b32`, `v_permlanex16_b32`) on
//! hosts supporting 32- or 64-lane waves, adapted from a VIctory fork.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, Target, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const THREADS: u32 = 128;
const OLD: u32 = 42;
const BASE: u32 = 0x1234_0000;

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

fn native(cross: bool, fi: bool, bc: bool, alias: bool, wave64: bool) -> NativeProgram {
    let mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let smov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
    let mut words = vec![
        smov(5, 128),
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0 (output byte offset)
        0x4A0A_00FF,
        BASE, // v_add_nc_u32 v5, BASE, v0
        mov(6, if alias { 256 + 5 } else { 128 + OLD }),
    ];
    words.push(if wave64 { 0xBEFE_0402 } else { smov(126, 2) }); // exec = s[2:3] / s2
    words.extend([
        0xD400_0006
            | (if cross { 0x378 } else { 0x377 }) << 16
            | u32::from(fi) << 11
            | u32::from(bc) << 12,
        (256 + if alias { 6 } else { 5 }) | (1 << 18),
    ]); // v_permlane[x]16_b32 v6, v5/v6, s0, s1
    words.push(if wave64 { 0xBEFE_04C1 } else { smov(126, 193) }); // restore EXEC
    words.extend([
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 6 << 8 | 7, // buffer_store_dword v6, v7, s[8:11], 0 offen
        0xBF81_0000,
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        float_mode: 0,
        vgprs: 8,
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
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn empty() -> crate::Container<'static> {
    crate::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    }
}

fn translate(native: &NativeProgram, target: Target) -> Result<HostShader, ShaderError> {
    let shader = super::translate_program_for(&empty(), native, target).map_err(|(_, e)| e)?;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation");
        assert_eq!(copy[4..20], shader.dxil[4..20], "container hash");
    }
    Ok(shader)
}

fn lower_per_lane_only(native: &NativeProgram, target: Target) -> Result<(), ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native).expect("io");
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        target,
        console_cf: false,
        per_lane_only: true,
    })
    .map(|_| ())
}

#[test]
fn permlane_translates_and_validates_across_forms() {
    for target in [NVIDIA, RDNA] {
        for wave64 in [false, true] {
            for cross in [false, true] {
                for fi in [false, true] {
                    for bc in [false, true] {
                        for alias in [false, true] {
                            let shader = translate(&native(cross, fi, bc, alias, wave64), target)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{target:?} wave64={wave64} cross={cross} fi={fi} bc={bc} alias={alias}: {e}"
                                    )
                                });
                            let want_wave = if wave64 && target.runs(64) { 64 } else { 32 };
                            assert_eq!(shader.wave_size(), Some(want_wave));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn permlane_fetch_inactive_inside_a_lane_branch_uses_console_flow_or_refuses() {
    let mut prog = native(true, true, false, false, false);
    let mut words: Vec<u32> = prog
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    // Skip the permutation when EXEC is empty. Per-lane structurisation turns
    // this into a host lane branch, so FI cannot read lanes that skipped.
    words.insert(8, 0xBF88_0002); // s_cbranch_execz +2 (to the EXEC restore)
    prog.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(matches!(
        lower_per_lane_only(&prog, NVIDIA),
        Err(ShaderError::Unsupported {
            what: "a permlane fetch from lanes outside the host branch",
            ..
        })
    ));
    // Full translation retries in console flow, where every lane runs the block
    // under an EXEC guard so FI reads inactive lanes exactly.
    translate(&prog, NVIDIA).expect("console flow lowers divergent FI permlane");
    assert!(super::last_module_summary().contains("console flow"));
}

#[test]
fn permlane_fetch_inactive_in_a_lane_exit_loop_is_not_all_lane() {
    // A single-block loop where lanes exit on `s_cbranch_execnz`: on iteration 2
    // some host lanes have left the loop, so `all_lane_blocks` must mark the loop
    // block false.
    let mut prog = native(true, true, false, false, false);
    let mut words: Vec<u32> = prog
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    // Replace the EXEC restore with a narrowing compare + back edge to the permlane.
    let permlane_at = 8;
    words.insert(permlane_at + 2, 0x7DA8_0085); // v_cmpx_gt_u32 exec_lo, 5, v0
    words.insert(permlane_at + 3, 0xBF89_FFFC); // s_cbranch_execnz back to permlane
    prog.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(matches!(
        lower_per_lane_only(&prog, NVIDIA),
        Err(ShaderError::Unsupported {
            what: "a permlane fetch from lanes outside the host branch",
            ..
        })
    ));
}

#[test]
fn permlane_invalid_modifiers_are_refused() {
    let mut prog = native(true, false, false, false, false);
    let mut words: Vec<u32> = prog
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    // Set opsel bit 2 (bit 13 of VOP3 word 0), which is invalid on v_permlane*.
    words[8] |= 1 << 13;
    prog.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(matches!(
        translate(&prog, NVIDIA),
        Err(ShaderError::Unsupported {
            what: "permlane input modifiers",
            ..
        })
    ));
}

#[test]
#[ignore = "hardware: 32- or 64-lane waves"]
fn permlane_rows_and_inactive_sources() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        xtp_testkit::skip("no-gpu hardware SM 6.6 device");
        return;
    };
    let target = host.target();
    if target.lanes_max < 32 {
        xtp_testkit::skip("no-gpu adapter waves below 32 lanes");
        return;
    }
    for wave64 in [false, true] {
        for cross in [false, true] {
            for fi in [false, true] {
                for bc in [false, true] {
                    for alias in [false, true] {
                        let shader = translate(&native(cross, fi, bc, alias, wave64), target)
                            .expect("lower permlane");
                        let (root, pso) =
                            host.compute_pipeline(&shader).expect("permlane pipeline");
                        for selectors in [
                            [0x7654_3210u32, 0xFEDC_BA98],
                            [0x89AB_CDEF, 0x0123_4567],
                            [0, 0],
                            [u32::MAX, u32::MAX],
                            [0xF10E_2D3C, 0x4B5A_6978],
                        ] {
                            for mask in [u32::MAX, 0x5555_5555, 0xFFFF_0000, 1, 0] {
                                let constants = [selectors[0], selectors[1], mask, mask];
                                let mut ud = vec![0; shader.user_data_dwords() as usize];
                                for u in &shader.user_data {
                                    ud[u.index as usize] = if u.root == RootType::Constants {
                                        constants[u.dword as usize]
                                    } else {
                                        0
                                    };
                                }
                                let out = host
                                    .dispatch(
                                        &root,
                                        &pso,
                                        &Dispatch {
                                            roots: vec![(0, Root::Constants(ud))],
                                            views: &[View::RawUav(THREADS)],
                                            samplers: &[],
                                            groups: [1, 1, 1],
                                        },
                                    )
                                    .expect("dispatch permlane");
                                for t in 0..THREADS {
                                    let pos = t % 16;
                                    let packed =
                                        u64::from(selectors[0]) | u64::from(selectors[1]) << 32;
                                    let pick = (packed >> (4 * pos)) as u32 & 15;
                                    let src = ((t & !15) ^ if cross { 16 } else { 0 }) | pick;
                                    let old = if alias { BASE + t } else { OLD };
                                    let want = if mask >> (t % 32) & 1 == 0 {
                                        old
                                    } else if fi || mask >> (src % 32) & 1 != 0 {
                                        BASE + src
                                    } else if bc {
                                        0
                                    } else {
                                        old
                                    };
                                    let got = out[0][t as usize];
                                    assert_eq!(
                                        got, want,
                                        "wave64={wave64} cross={cross} fi={fi} bc={bc} alias={alias} selectors={selectors:x?} mask={mask:x} lane={t}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
