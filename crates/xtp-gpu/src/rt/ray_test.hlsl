#ifdef GROUP_BASE
// Bound as a RayQuery splice with a group base: root constants at b0
// (USER_DATA_SPACE = 0, group base at dword 1 to check
// DestOffsetIn32BitValues), TLAS at t240, space 1, and output at u0.
cbuffer UserData : register(b0) {
    uint tag;
    uint3 group_base;
};
RaytracingAccelerationStructure scene : register(t240, space1);
#ifdef ROOT_UAV_TABLE
RWByteAddressBuffer result : register(u0, space1);
#else
RWByteAddressBuffer result : register(u0);
#endif
#define ROOT
#elif defined(SPLICED)
// Bound as a RayQuery splice binds it: t240 (TLAS_REGISTER) in the root
// views' space (ROOT_CBV_SPACE), under the root signature the host pipeline
// makes for it.
RaytracingAccelerationStructure scene : register(t240, space1);
RWByteAddressBuffer result : register(u0);
#define ROOT
#else
RaytracingAccelerationStructure scene : register(t0);
RWByteAddressBuffer result : register(u0);
#define ROOT [RootSignature("SRV(t0), UAV(u0)")]
#endif

#ifdef GROUP_BASE
ROOT
[numthreads(2, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    RayDesc ray;
    ray.Origin = float3(gtid.x * 4, 0, -2);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 8;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    uint base = gid.x * 32;
    result.Store2(base + 8 * gtid.x, uint2(hit, hit ? asuint(query.CommittedRayT()) : 0));
    if (gtid.x == 0) {
        result.Store4(base + 16, uint4(tag, group_base));
    }
}
#else
ROOT
[numthreads(2, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    RayDesc ray;
    ray.Origin = float3(id.x * 4, 0, -2);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0;
    ray.TMax = 8;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    bool hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    result.Store2(8 * id.x, uint2(hit, hit ? asuint(query.CommittedRayT()) : 0));
}
#endif
