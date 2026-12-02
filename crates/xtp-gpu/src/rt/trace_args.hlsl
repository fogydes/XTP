// The commands of a trace dispatch whose group counts the GPU wrote. The
// command count leads (bytes 0 to 3). Each command from byte 8 holds the
// TLAS root SRV resolved at submission (an empty TLAS when none was
// published: every ray misses), optionally three zero group-base constants
// (flag 2, 32-byte commands; flag 8 places the base before the TLAS SRV to
// keep root parameter indices ascending), and the title's dispatch, clamped
// to D3D12's 65535 groups per dimension (24-byte commands without the base).
// Flag 1 reads the command count from `count`; flag 4 counts active records
// whose group counts were clamped into `clamped`.
cbuffer Shape : register(b0) { uint records; uint stride; uint flags; }
ByteAddressBuffer tlas : register(t0);
RWByteAddressBuffer arguments : register(u0);
RWByteAddressBuffer count : register(u1);
RWByteAddressBuffer commands : register(u2);
RWByteAddressBuffer clamped : register(u3);

[RootSignature("RootConstants(num32BitConstants=3,b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3)")]
[numthreads(64, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x;
    uint active = (flags & 1u) != 0 ? min(count.Load(0), records) : records;
    if (i == 0) commands.Store(0, active);
    if (i >= active) return;
    uint3 groups = arguments.Load3(i * stride);
    uint3 bounded = min(groups, 65535u);
    if ((flags & 4u) != 0 && any(groups > 65535u)) {
        uint prev;
        clamped.InterlockedAdd(0, 1u, prev);
    }
    if ((flags & 2u) != 0) {
        uint at = 8 + i * 32;
        if ((flags & 8u) != 0) {
            commands.Store3(at, uint3(0, 0, 0));
            commands.Store2(at + 12, tlas.Load2(0));
        } else {
            commands.Store2(at, tlas.Load2(0));
            commands.Store3(at + 8, uint3(0, 0, 0));
        }
        commands.Store3(at + 20, bounded);
    } else {
        uint at = 8 + i * 24;
        commands.Store2(at, tlas.Load2(0));
        commands.Store3(at + 8, bounded);
        commands.Store(at + 20, 0);
    }
}
