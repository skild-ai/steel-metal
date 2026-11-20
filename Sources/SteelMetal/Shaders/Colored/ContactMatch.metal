static inline MatchPose colored_match_pose(const device float4* poses, const device float4* scene, int body) {
    if (body < 0) return MatchPose{float3(0),float4(0,0,0,1)};
    const device float4* pose = poses + P_BODY + 2*body;
    return MatchPose{pose[0].xyz-rotate(pose[1],Bodies{scene}.centre_local(body)),pose[1]};
}

kernel void colored_contact_match(const device float4* scene [[buffer(0)]], const device float4* poses [[buffer(2)]],
        device atomic_uint* counts [[buffer(4)]], device float4* contacts [[buffer(6)]], device atomic_uint* schedule [[buffer(7)]],
        device MatchSample* allNow [[buffer(8)]], const device MatchSample* allOld [[buffer(9)]], constant uint& stage [[buffer(10)]],
        constant float2& limits [[buffer(11)]], constant ulong* strides [[buffer(20)]], uint3 index [[thread_position_in_grid]]) {
    const uint c=index.x;
    if (c >= MAXC) return;
    const uint i=index.z*MAXC+c;
    counts=batch_plane(counts,strides[4],index.z);
    if (!load(counts+3u)) {
        if (!stage) allNow[i]=allOld[i];
        return;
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
        pack_match(allNow[i],uint4(1+index.z*MATCH_WORLDS+world,uint(min(sa.x,sb.x)),uint(max(sa.x,sb.x)),feature),pa,pb,n,qa,qb);
        return;
    }
    contacts[6*MAXC+c]=as_type<float4>(uint4(allNow[i].id.yz,uint(allNow[i].link.w),0));
#if MATCH_CONTACTS == 2
    const int old=allNow[i].link.z;
    if (old>=0 && match_replay(allNow[i],allOld[old],qa,qb,limits.x,limits.y,pa,pb,n)) {
        contacts[5*c]=float4(0.5f*(pa+pb),dot(pb-pa,n));
        contacts[5*c+1].xyz=flip ? -n:n;
    }
#endif
}
