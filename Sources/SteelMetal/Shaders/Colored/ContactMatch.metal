static inline MatchPose colored_match_pose(const device float4* poses, const device float4* scene, int body) {
    if (body < 0) return MatchPose{float3(0),float4(0,0,0,1)};
    const device float4* pose = poses + P_BODY + 2*body;
    return MatchPose{pose[0].xyz-rotate(pose[1],Bodies{scene}.centre_local(body)),pose[1]};
}

kernel void colored_contact_match(const device float4* scene [[buffer(0)]], const device float4* poses [[buffer(2)]],
        device atomic_uint* counts [[buffer(4)]], device float4* contacts [[buffer(6)]], device atomic_uint* schedule [[buffer(7)]],
        device MatchSample* frame0 [[buffer(8)]], device MatchSample* frame1 [[buffer(9)]], constant uint3& part [[buffer(10)]],
        device atomic_uint* heads0 [[buffer(12)]], device atomic_uint* heads1 [[buffer(13)]],
        device uint* phases [[buffer(14)]],
        constant float2& limits [[buffer(11)]], constant ulong* strides [[buffer(20)]], uint3 index [[thread_position_in_grid]]) {
    const uint c=index.x;
    if (c >= MAXC) return;
    const uint base = index.z * MAXC;
    counts = batch_plane(counts, strides[4], index.z);
    phases += 2 * index.z;
    const uint stage = part.x, turn = part.y;
    const bool detect = load(counts + 3u) != 0;
    // The last encoding turn is immutable until the next dispatch. With a skipped detection
    // both generations keep their previous identities, including unresolved and broken rows.
    const uint frame = stage == 0 ? (phases[1 - turn] ^ uint(detect)) : phases[turn];
    if (stage == 0 && c == 0) phases[turn] = frame;
    if (!detect) return;
    device MatchSample* now = (frame ? frame1 : frame0) + base;
    const device MatchSample* old = (frame ? frame0 : frame1) + base;
    device atomic_uint* heads = (frame ? heads1 : heads0) + base;
    const device uint* buckets = reinterpret_cast<const device uint*>(heads);
    const device uint* previous = reinterpret_cast<const device uint*>((frame ? heads0 : heads1) + base);
    if (stage == 0) {
        now[c].id.x = 0;
        atomic_store_explicit(heads + c, 0, memory_order_relaxed);
    } else {
        if (!now[c].id.x) return;
        if (stage == 1) { match_insert(c, MAXC, now, heads); return; }
        if (stage == 2) { match_find(c, MAXC, limits.x, limits.y, part.z != 0, now, old, previous); return; }
        if (stage == 3) { match_claim(c, MAXC, now, old, buckets, previous); return; }
    }
    if (c>=min(load(counts+1u),uint(MAXC))) return;
    scene=batch_const_plane(scene,strides[0],index.z);
    poses=batch_const_plane(poses,strides[2],index.z);
    contacts=batch_plane(contacts,strides[6],index.z);
    schedule=batch_plane(schedule,strides[7],index.z);
    if (!load(schedule+S_ROWOF+c)) return;
    const auto ids=ManifoldContactIDs::from_storage(contacts[5*c+2]);
    const float4 sa=scene[SF_MATCH_SHAPE+ids.words.y], sb=scene[SF_MATCH_SHAPE+ids.words.z];
    const int world=max(0,int(max(sa.y,sb.y)));
    const bool flip=sa.x>sb.x;
    const MatchPose qa=colored_match_pose(poses,scene,flip ? ids.b():ids.a());
    const MatchPose qb=colored_match_pose(poses,scene,flip ? ids.a():ids.b());
    const float4 mid=contacts[5*c];
    float3 n=contacts[5*c+1].xyz*(flip ? -1.0f:1.0f);
    float3 pa=mid.xyz-n*(0.5f*mid.w), pb=mid.xyz+n*(0.5f*mid.w);
    if (!stage) {
        uint feature=ids.words.w;
        if (uint(sa.x)!=ids.words.y) feature^=ids.words.y*0x9e3779b1u;
        if (uint(sb.x)!=ids.words.z) feature^=ids.words.z*0x85ebca6bu;
        pack_match(now[c],uint4(1+index.z*MATCH_WORLDS+world,uint(min(sa.x,sb.x)),uint(max(sa.x,sb.x)),feature),pa,pb,n,qa,qb);
        return;
    }
    contacts[6*MAXC+c]=as_type<float4>(uint4(now[c].id.yz,uint(now[c].link.w),0));
#if MATCH_CONTACTS == 2
    const int matched=now[c].link.z;
    if (matched>=0 && match_replay(now[c],old[matched],qa,qb,limits.x,limits.y,pa,pb,n)) {
        contacts[5*c]=float4(0.5f*(pa+pb),dot(pb-pa,n));
        contacts[5*c+1].xyz=flip ? -n:n;
    }
#endif
}
