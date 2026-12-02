//! The proof by play (`lower/rayquery/proof.rs`, `play.rs`) against what
//! it must refuse: the counterexamples of the Codex review of eb7d7d8, each
//! a change to the family A program of `rayquery_tests` (this module's
//! parent, whose program and helpers it plays) that the proof accepted
//! before.

use super::{family_a, family_a_with, ir, planted};
use crate::emit::lower::rayquery::proof::{self, Prover};
use crate::emit::lower::rayquery::splice;
use crate::emit::lower::rayquery::world::{Root, World};

/// What the proof of `native`'s walk at `site` says: its report, or why it
/// refused.
fn proven(
    native: &crate::native::NativeProgram,
    site: &crate::emit::lower::rayquery::Site,
) -> Result<proof::Report, &'static str> {
    proof::prove(&ir(native), native, site).map_err(|f| f.why)
}

/// The words the code after the walk stores are compared bit for bit, not
/// as floats within a tolerance (point 2): the walk's hit register holds a
/// node pointer, the query's a 1, and a program that stores it raw stores
/// other words (33 and 1 read as floats are both near 0).
#[test]
fn rayquery_proof_compares_stored_words_exactly() {
    let (native, site) = family_a();
    assert!(proven(&native, &site).is_ok());
    let (native, site) = family_a_with(|t| {
        t.replace(
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n",
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n    \
             buffer_store_dword v8, v2, s[8:11], 0 offen offset:128\n",
        )
    });
    assert_eq!(
        proven(&native, &site).map(|_| ()),
        Err("a spliced program that stores other values than its walk")
    );
}

/// A lane counts as past its cap only once it has made the cap's
/// intersections (point 3): a walk that forces its count register past the
/// cap and zeroes t in lanes 0-11, at the end of each of its rounds, hid
/// their wrong distances from the comparison.
#[test]
fn rayquery_proof_refuses_a_cap_the_walk_never_reached() {
    let (native, site) = family_a_with(|t| {
        t.replace(
            "next:\n",
            "next:\n    \
             v_mbcnt_lo_u32_b32 v42, -1, 0\n    \
             v_cmp_le_u32 vcc_lo, 12, v42\n    \
             v_cndmask_b32 v9, lit(0x00010000), v9, vcc_lo\n    \
             v_cndmask_b32 v4, 0, v4, vcc_lo\n",
        )
    });
    assert_eq!(
        proven(&native, &site).map(|_| ()),
        Err("a ray-tracing walk that claims its cap without reaching it")
    );
}

/// The lanes that leave the walk are the lanes the query answered (point
/// 6). Here EXEC is widened to the whole wave between the empty-structure
/// check and the walk: on an empty structure the console's program leaves
/// by the skip path in its one lane, while the spliced one queries in 32
/// and goes on in those. Every stored word is the same (a miss is FLT_MAX
/// in all lanes), which the comparison accepted.
#[test]
fn rayquery_proof_compares_the_lanes_that_leave_the_walk() {
    let (native, site) = family_a_with(|t| {
        t.replace(
            "    s_cbranch_scc0 @skip\n",
            "    s_cbranch_scc0 @skip\n    s_mov_b32 exec_lo, -1\n",
        )
    });
    let p = ir(&native);
    let spliced = splice(p.clone(), &site).unwrap();
    let prover = Prover::new(&site, &native, &p, &spliced).unwrap();
    // Lane 0 alone in the tile, an empty structure.
    let plant = planted([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    let played = prover
        .play(0, 0, Root::Empty, &plant, &mut |_, _| World::empty())
        .unwrap_or_else(|f| panic!("{f:?}"));
    assert_eq!(played.guest.len(), played.host.len());
    assert_eq!(
        prover
            .compare(0, &played, &mut proof::Report::default())
            .map_err(|f| f.why),
        Err("a ray-tracing walk whose lanes at its exit are not the query's")
    );
}

/// Two walks in one compute shader reading two distinct TLAS descriptors
/// (`0x20` and `0x30`), with a sentinel `ds_write_b32` outside both walks,
/// prove together by play and lower to two DXR root SRVs (`t240`, `t241`).
#[test]
fn rayquery_proves_and_translates_two_sites_and_two_tlases() {
    use crate::emit::lower::rayquery::{self, Kind, Site, Source, TLAS_REGISTER, ray_flags};
    use crate::ir::{EXEC, Reg};

    let t1 = super::family_a_text();
    let t2: String = t1
        .lines()
        .map(|line| {
            let trimmed = line.trim();
            if let Some(lbl) = trimmed.strip_suffix(':') {
                if lbl.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return format!("{lbl}_2:");
                }
            } else if let Some((head, lbl)) = line.rsplit_once('@') {
                return format!("{head}@{lbl}_2");
            }
            line.to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace(
            "s_load_dwordx4 s[4:7], s[2:3], null",
            "s_load_dwordx4 s[4:7], s[2:3], 0x000010",
        )
        .replace("0x000020", "0x000050")
        .replace(
            "buffer_store_dword v1, v2, s[8:11], 0 offen",
            "buffer_store_dword v1, v2, s[8:11], 0 offen offset:128",
        );
    let combined = format!(
        "    s_mov_b32 s72, s0\n{}\n    s_mov_b32 s0, s72\n    v_mov_b32 v40, 0\n    v_mov_b32 v41, 0\n{}",
        t1.replace("    s_endpgm", "")
            .replace("walk:\n", "    ds_write_b32 v13, v8\nwalk:\n"),
        t2
    );
    let (words, labels) = crate::emit::lower::rayquery::asm::assemble(&combined);
    let (_, base_site) = family_a();
    let mut native = super::family_a().0;
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let site1 = Site {
        header: labels["walk"],
        exit: labels["after"],
        skip: Some(labels["skip"]),
        ..base_site
    };
    let site2 = Site {
        header: labels["walk_2"],
        exit: labels["after_2"],
        skip: Some(labels["skip_2"]),
        results: &[(8, Kind::Hit), (4, Kind::T), (9, Kind::Count)],
        kept: &[Reg::S(EXEC)],
        flags: ray_flags::FORCE_OPAQUE | ray_flags::CULL_BACK_FACING_TRIANGLES,
        tlas: Source {
            user_sgpr: 0,
            offset: 0x50,
        },
        ..base_site
    };
    let sites = [site1, site2];
    let p = ir(&native);
    let (_, indices) = rayquery::site_tlas_indices(&sites).unwrap();
    let report =
        proof::prove_all(&p, &native, &sites, &indices).unwrap_or_else(|f| panic!("{f:?}"));
    assert_eq!(report.worlds, proof::WORLDS);
    let host_p = rayquery::spliced_all(p, &native, &sites).unwrap();
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: vec![],
    };
    let st = crate::structure::structure(&host_p).unwrap();
    let res = crate::resource::track_native(&host_p, &native, Some(&st)).unwrap();
    let io = crate::io::raise(&host_p, &native).unwrap();
    let cs = crate::emit::emit_for(
        &c,
        &native,
        &host_p,
        &st,
        &io,
        &res,
        crate::emit::Target::ANY,
    )
    .unwrap();
    assert_eq!(cs.root_srvs, [TLAS_REGISTER, TLAS_REGISTER + 1]);
    let b = super::bindings(&cs.dxil);
    assert!(b.contains(&[4, 1, 240, 240, 16, 0]), "{b:?}");
    assert!(b.contains(&[4, 1, 241, 241, 16, 0]), "{b:?}");
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        v.validate(&mut cs.dxil.clone()).expect("DXIL validation");
    }
}

/// First-hit-and-end-search with `Kind::T` (`World::matches_any_hit_t`): a walk
/// that stops on its first accepted hit proves with
/// `ACCEPT_FIRST_HIT_AND_END_SEARCH`, even when a farther triangle is visited
/// before a closer one; without that flag, or with a wrong mask, culling flag,
/// t register, or non-hit t, the proof refuses it.
#[test]
fn rayquery_proof_accepts_and_refuses_first_hit_t() {
    use crate::emit::lower::rayquery::world::Blas;
    use crate::emit::lower::rayquery::{Kind, Site, ray_flags};

    // Modify family A so a lane leaves both BLAS and TLAS loops on its first
    // accepted triangle hit (`s_andn2_b32 s29, s29, vcc_lo`).
    let (native, base_site) = family_a_with(|t| {
        t.replace(
            "    v_cndmask_b32 v8, v8, v28, vcc_lo\n",
            "    v_cndmask_b32 v8, v8, v28, vcc_lo\n    s_andn2_b32 s29, s29, vcc_lo\n",
        )
    });
    let first_hit_site = Site {
        flags: ray_flags::FORCE_OPAQUE
            | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH
            | ray_flags::CULL_BACK_FACING_TRIANGLES,
        ..base_site
    };
    let p = ir(&native);
    assert!(proven(&native, &first_hit_site).is_ok());

    // Plant a pair leaf whose first triangle is farther (z = 5) than its second
    // (z = 3): the first-hit walk visits z = 5 first and stops with t = 5.
    let two_tris = |_: &[(usize, crate::emit::lower::rayquery::world::Ray)],
                    _: &mut crate::emit::lower::rayquery::world::Rng| {
        super::one_instance(Blas {
            leaves: vec![vec![super::a_at(5.0), super::a_at(3.0)]],
            cycle: None,
        })
    };
    let plant = planted([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], 100.0);
    // With ACCEPT_FIRST_HIT_AND_END_SEARCH: t = 5.0 is a real hit, accepted.
    let spliced_fh = splice(p.clone(), &first_hit_site).unwrap();
    let prover_fh = Prover::new(&first_hit_site, &native, &p, &spliced_fh).unwrap();
    let played_fh = prover_fh
        .play(0, 0, Root::Box, &plant, &mut { two_tris })
        .unwrap();
    assert!(
        prover_fh
            .compare(0, &played_fh, &mut proof::Report::default())
            .is_ok()
    );
    // Without ACCEPT_FIRST_HIT_AND_END_SEARCH: closest hit is 3.0, so t = 5.0
    // is refused (`matches_any_hit_t` is not taken).
    let spliced_ch = splice(p.clone(), &base_site).unwrap();
    let prover_ch = Prover::new(&base_site, &native, &p, &spliced_ch).unwrap();
    let played_ch = prover_ch
        .play(0, 0, Root::Box, &plant, &mut { two_tris })
        .unwrap();
    assert_eq!(
        prover_ch
            .compare(0, &played_ch, &mut proof::Report::default())
            .map_err(|f| f.why),
        Err("a ray-tracing walk whose t is not the host's")
    );

    // Wrong mask, wrong culling flag, and wrong t register are still refused.
    assert!(
        proven(
            &native,
            &Site {
                mask: 0xff,
                ..first_hit_site
            }
        )
        .is_err()
    );
    assert!(
        proven(
            &native,
            &Site {
                flags: ray_flags::FORCE_OPAQUE | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH,
                ..first_hit_site
            }
        )
        .is_err()
    );
    assert!(
        proven(
            &native,
            &Site {
                results: &[(8, Kind::Hit), (5, Kind::T), (9, Kind::Count)],
                ..first_hit_site
            }
        )
        .is_err()
    );

    // A first-hit walk that returns a bogus t (t + 1.0, not a real hit in the
    // world) is refused even with ACCEPT_FIRST_HIT_AND_END_SEARCH.
    let (bogus, bogus_base) = family_a_with(|t| {
        t.replace(
            "    v_cndmask_b32 v8, v8, v28, vcc_lo\n",
            "    v_add_f32 v33, 1.0, v33\n    \
             v_cndmask_b32 v4, v4, v33, vcc_lo\n    \
             v_cndmask_b32 v8, v8, v28, vcc_lo\n    \
             s_andn2_b32 s29, s29, vcc_lo\n",
        )
    });
    let bogus_site = Site {
        flags: first_hit_site.flags,
        ..bogus_base
    };
    assert_eq!(
        proven(&bogus, &bogus_site).map(|_| ()),
        Err("a ray-tracing walk whose t is not the host's")
    );
}

/// Read-modify-write of stored memory (`Play::written`): a program that reads
/// back a buffer word it stored after the walk proves with a sound site and is
/// refused with a wrong mask or t register; a walk that reads a stored buffer
/// word itself is refused as reading outside its world.
#[test]
fn rayquery_proof_models_rmw_stored_memory() {
    use crate::emit::lower::rayquery::{Kind, Site};

    let (native, site) = family_a_with(|t| {
        t.replace(
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n",
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n    \
             buffer_load_dword v3, v2, s[8:11], 0 offen\n    \
             v_add_nc_u32 v3, 1, v3\n    \
             buffer_store_dword v3, v2, s[8:11], 0 offen offset:128\n",
        )
    });
    assert!(proven(&native, &site).is_ok());
    assert!(proven(&native, &Site { mask: 0xff, ..site }).is_err());
    assert!(
        proven(
            &native,
            &Site {
                results: &[(8, Kind::Hit), (5, Kind::T), (9, Kind::Count)],
                ..site
            }
        )
        .is_err()
    );

    // A walk that reads a buffer address written before the walk must still be
    // refused ("the walk reads memory outside its world").
    let (leaky, leaky_site) = family_a_with(|t| {
        t.replace(
            "    s_mov_b32 s28, exec_lo\n",
            "    s_mov_b32 s28, exec_lo\n    \
             v_mov_b32 v38, 0\n    \
             buffer_store_dword v38, v38, s[8:11], 0 offen\n",
        )
        .replace(
            "walk:\n",
            "walk:\n    \
             buffer_load_dword v38, v38, s[8:11], 0 offen\n",
        )
    });
    assert_eq!(
        proven(&leaky, &leaky_site).map(|_| ()),
        Err("the walk reads memory outside its world")
    );
}

/// LDS reads outside a walk (`proven_lds` + proof by play): a program that
/// keeps disjoint state in LDS outside the walk proves, while one that reads
/// LDS written by the walk or uses an unmodelled LDS read (`src_lds_direct`)
/// outside the walk is refused.
#[test]
fn rayquery_proof_checks_lds_outside_walk() {
    use crate::emit::lower::rayquery::Site;

    // Disjoint LDS word at offset 2040 written before the walk and read after.
    let (disjoint, site) = family_a_with(|t| {
        t.replace(
            "    s_mov_b32 s28, exec_lo\n",
            "    s_mov_b32 s28, exec_lo\n    \
             v_mov_b32 v38, lit(0x000007f8)\n    \
             v_mov_b32 v39, lit(0x12345678)\n    \
             ds_write_b32 v38, v39\n",
        )
        .replace(
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n",
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n    \
             v_mov_b32 v38, lit(0x000007f8)\n    \
             ds_read_b32 v39, v38\n    \
             buffer_store_dword v39, v2, s[8:11], 0 offen offset:128\n",
        )
    });
    assert!(proven(&disjoint, &site).is_ok());
    assert!(proven(&disjoint, &Site { mask: 0xff, ..site }).is_err());

    // Walk writes its hit register v8 into LDS at offset 2040, and post-walk
    // code reads it and stores it: guest stores v8, host stores noise -> refused.
    let (comm, comm_site) = family_a_with(|t| {
        t.replace(
            "next:\n",
            "next:\n    \
             v_mov_b32 v38, lit(0x000007f8)\n    \
             ds_write_b32 v38, v8\n",
        )
        .replace(
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n",
            "    buffer_store_dword v1, v2, s[8:11], 0 offen\n    \
             v_mov_b32 v38, lit(0x000007f8)\n    \
             ds_read_b32 v39, v38\n    \
             buffer_store_dword v39, v2, s[8:11], 0 offen offset:128\n",
        )
    });
    assert_eq!(
        proven(&comm, &comm_site).map(|_| ()),
        Err("a spliced program that stores other values than its walk")
    );

    // Unmodelled LDS read (`src_lds_direct`) outside the walk is still refused
    // statically even through `proof::prove` (`proven_lds = true`).
    let (mut direct, direct_site) = family_a();
    let patch_at = direct_site.exit;
    // Patch first instruction of `after:` with `v_mov_b32 v1, src_lds_direct`
    // (0x7E02_02FE).
    direct.code[patch_at..patch_at + 4].copy_from_slice(&0x7E02_02FEu32.to_le_bytes());
    assert_eq!(
        proven(&direct, &direct_site).map(|_| ()),
        Err("a ray-tracing walk with a memory effect the query does not have")
    );
}

/// Planted preamble words (`Site::plant`): a preamble guard that skips the walk
/// unless a buffer word holds a large threshold fails without planting, proves
/// with planting, and still refuses wrong descriptions or out-of-bounds plants.
#[test]
fn rayquery_proof_plants_preamble_words() {
    use crate::emit::lower::rayquery::{Plant, Site, Source};

    let (native, site) = family_a_with(|t| {
        t.replace(
            "    s_cbranch_execz @store\n",
            "    s_cbranch_execz @store\n    \
             s_load_dwordx4 s[68:71], s[2:3], 0x000080\n    \
             s_buffer_load_dword s68, s[68:71], 0x000044\n    \
             v_cmp_gt_f32 vcc_lo, s68, lit(0x47000000)\n    \
             s_and_b32 exec_lo, exec_lo, vcc_lo\n    \
             s_cbranch_execz @store\n",
        )
    });
    // Without planting, `sane()` floats are < 512.0 so the wave never reaches the walk.
    assert_eq!(
        proven(&native, &site).map(|_| ()),
        Err("a proof by play whose worlds do not exercise the walk")
    );
    const PLANT: &[Plant] = &[Plant {
        buffer: Source {
            user_sgpr: 0,
            offset: 0x80,
        },
        offset: 0x44,
        word: 65536.0f32.to_bits(),
    }];
    let planted_site = Site {
        plant: PLANT,
        ..site
    };
    assert!(proven(&native, &planted_site).is_ok());
    assert!(
        proven(
            &native,
            &Site {
                mask: 0xff,
                ..planted_site
            }
        )
        .is_err()
    );

    const BAD_PLANT: &[Plant] = &[Plant {
        buffer: Source {
            user_sgpr: 0,
            offset: 0x80,
        },
        offset: 0x400_0000,
        word: 0,
    }];
    assert_eq!(
        proven(
            &native,
            &Site {
                plant: BAD_PLANT,
                ..site
            }
        )
        .map(|_| ()),
        Err("a planted buffer word outside the play's buffers")
    );
}
