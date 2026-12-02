//! `559d9f0184e15fe3`, the local lights' checkerboard shadow mask (family A,
//! `docs/analysis/rt-dxr.md` section 4.1): one shadow ray per checkerboard
//! pixel of an 8x8 tile, whose hit and t feed the tile's shadow mask and
//! penumbra classification.
//!
//! Described by hand from its disassembly (never committed):
//!
//! * the walk is the loop from 0x14a8 to its exit at 0x20b8; the check of the
//!   structure's root before it branches to 0x20b0 when it reads empty;
//! * the ray is in v[11, 14, 13] (origin), v15 (t-max) and v[18, 19, 53]
//!   (direction), with t-min 0;
//! * the walk keeps instances whose mask has a bit of 0xc0: at 0x16f0..0x16fc
//!   `s_brev_b32 s9, -4` synthesises `0x3fff_ffff` and `s_cmp_lt_u32 s9, s4`
//!   tests `s4 > 0x3fff_ffff` on the instance descriptor word at +0x30
//!   (`id | mask << 24`), which holds iff `(mask & 0xc0) != 0` (`rt-dxr.md`
//!   section 4.1 listed 0x10 before reading this bit-reversed comparison;
//!   there is no 0x10 mask test in the walk). It takes every triangle as
//!   opaque, ends search on the first accepted hit (`v47 = 0` drops the lane
//!   from both BLAS and TLAS loops) and leaves back-facing triangles out;
//! * the code after the walk reads whether it hit (v17, a node pointer), its
//!   t (v15), its iteration count (v24, against 0xfffe) and EXEC, which the
//!   walk narrows and restores;
//! * the structure's buffer descriptor is at 0x60 of the table in user SGPR 5.

use super::super::{Kind, Plant, Site, Source, ray_flags};
use crate::ir::{EXEC, Reg};

/// The site, by the fingerprint of the program's code.
pub(super) const SITES: (u64, &[Site]) = (
    0x8CF4_FEA5_E616_778D,
    &[Site {
        header: 0x14a8,
        exit: 0x20b8,
        skip: Some(0x20b0),
        origin: [11, 14, 13],
        direction: [18, 19, 53],
        t_max: 15,
        t_min: 0,
        mask: 0xc0,
        flags: ray_flags::FORCE_OPAQUE
            | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH
            | ray_flags::CULL_BACK_FACING_TRIANGLES,
        results: &[(17, Kind::Hit), (15, Kind::T), (24, Kind::Count)],
        kept: &[Reg::S(EXEC)],
        cap: Some(0xfffe),
        tlas: Source {
            user_sgpr: 5,
            offset: 0x60,
        },
        plant: &[
            // Viewport width and height at +0x44/+0x48 of the CBV at (s5, +0x80)
            // so random tile coordinates (0..16376) pass the bounds check at 0xd04.
            Plant {
                buffer: Source {
                    user_sgpr: 5,
                    offset: 0x80,
                },
                offset: 0x44,
                word: 65536.0f32.to_bits(),
            },
            Plant {
                buffer: Source {
                    user_sgpr: 5,
                    offset: 0x80,
                },
                offset: 0x48,
                word: 65536.0f32.to_bits(),
            },
        ],
    }],
);
