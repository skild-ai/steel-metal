// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Embedded Heun / SSPRK3. Reuse the rejected Heun predictor as stage two.
constant float flowA[3][2] = {{0}, {1}, {0.25f, 0.25f}};
constant float flowB[3] = {1.0f / 6, 1.0f / 6, 2.0f / 3};
constant float flowE[3] = {-1.0f / 3, -1.0f / 3, 2.0f / 3};
constant bool FLOW_PREDICT [[function_constant(0)]];
inline void steel_evaluate_flow_stage(constant Params& P,
                                      const device int* topo,
                                      const device float* dofParams,
                                      const device XForm* xp,
                                      const device XForm* xc,
                                      const device float4* axes,
                                      const device float* mass,
                                      const device float4* principal,
                                      const device float4* com,
                                      device FlowScalar* qStage,
                                      const device FlowScalar* vStage,
                                      device FlowScalar* acceleration,
                                      uint art,
                                      int slot,
                                      bool transporting,
                                      const thread FlowScalar* raw,
                                      const thread FlowScalar* stageT,
                                      thread FlowScalar* kq,
                                      thread FlowScalar* kv,
                                      thread FlowScalar* kt,
                                      thread FlowABAScratch& abaScratch,
                                      thread FlowTransportScratch& transportScratch) {
    int js = T_AJS(art), je = T_AJS(art + 1), ds = T_ADS(art), n = T_ADC(art);
    int cs = T_JQS(js), nc = T_JQS(je) - cs;
    for (int c = 0; c < nc; c++) {
        qStage[cs + c] = raw[c];
        kq[slot * STEEL_FLOW_COORDS + c] = 0;
    }
    for (int j = js; j < je; j++) {
        int type = T_JT(j), c = T_JQS(j), d = T_JQD(j);
        if (type == JOINT_FIXED)
            continue;
        if (type == JOINT_REVOLUTE || type == JOINT_PRISMATIC) {
            kq[slot * STEEL_FLOW_COORDS + c - cs] = vStage[d];
            continue;
        }
        int qc = c + (type == JOINT_FREE ? 3 : 0), vd = d + (type == JOINT_FREE ? 3 : 0);
        FlowVector4 rotation = FlowVector4(raw[qc - cs], raw[qc - cs + 1], raw[qc - cs + 2], raw[qc - cs + 3]);
        FlowVector w = FlowVector(vStage[vd], vStage[vd + 1], vStage[vd + 2]);
        FlowVector4 derivative = 0.5f * qmul(FlowVector4(w, 0), rotation);
        FlowVector4 normalized = normalize(rotation);
        for (int k = 0; k < 4; k++) {
            kq[slot * STEEL_FLOW_COORDS + qc - cs + k] = derivative[k];
            qStage[qc + k] = normalized[k];
        }
        if (type == JOINT_FREE) {
            FlowVector arm = xpoint(xinv(xc[j]), com[T_JC(j)].xyz);
            FlowVector v = FlowVector(vStage[d], vStage[d + 1], vStage[d + 2]) - cross(w, qrot(normalized, arm));
            for (int k = 0; k < 3; k++)
                kq[slot * STEEL_FLOW_COORDS + c - cs + k] = v[k];
        }
    }
    steel_general_aba_evaluate(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage, acceleration,
                               art, abaScratch, transporting, stageT, kt + slot * MAX_DOFS, transportScratch);
    for (int d = 0; d < n; d++)
        kv[slot * MAX_DOFS + d] = acceleration[ds + d];
    if (transporting) {
        // Space angular velocities use right-invariant fields:
        // [u,v] = -u x v; scalar and COM translation fields commute.
        for (int j = js; j < je; j++) {
            int type = T_JT(j);
            if (type != JOINT_BALL && type != JOINT_FREE)
                continue;
            int d = T_JQD(j) - ds + (type == JOINT_FREE ? 3 : 0);
            FlowVector u = FlowVector(vStage[ds + d], vStage[ds + d + 1], vStage[ds + d + 2]);
            FlowVector v = FlowVector(stageT[d], stageT[d + 1], stageT[d + 2]);
            FlowVector bracket = 0.5f * cross(u, v);
            for (int k = 0; k < 3; k++)
                kt[slot * MAX_DOFS + d + k] += bracket[k];
        }
    }
}

kernel void steel_adaptive_flow(constant Params& P [[buffer(0)]],
                                const device int* topo [[buffer(1)]],
                                const device float* dofParams [[buffer(2)]],
                                const device XForm* xp [[buffer(3)]],
                                const device XForm* xc [[buffer(4)]],
                                const device float4* axes [[buffer(5)]],
                                const device float* mass [[buffer(6)]],
                                const device float4* principal [[buffer(7)]],
                                const device float4* com [[buffer(8)]],
                                const device FlowScalar* incomingVelocity [[buffer(9)]],
                                device FlowScalar* q [[buffer(10)]],
                                const device FlowScalar* qd [[buffer(11)]],
                                device FlowScalar* acceleration [[buffer(12)]],
                                device FlowScalar* qStage [[buffer(13)]],
                                device FlowScalar* vStage [[buffer(14)]],
                                device uint* failed [[buffer(15)]],
                                device FlowScalar* suggested [[buffer(16)]],
                                constant float& tolerance [[buffer(17)]],
                                const device FlowScalar* initialQ [[buffer(18)]],
                                device FlowScalar* positionVelocity [[buffer(19)]],
                                const device uint* active [[buffer(20)]],
                                const device FlowScalar* forceVelocity [[buffer(21)]],
                                const device int* rowCount [[buffer(22)]],
                                const device int* rowMeta [[buffer(23)]],
                                const device FlowVector4* worldCom [[buffer(24)]],
                                const device FlowScalar* jointS [[buffer(25)]],
                                device FlowVector4* centroidalTargets [[buffer(26)]],
                                const device int* rowType [[buffer(28)]],
#if STEEL_FLOW_DIFFERENTIAL
                                constant uint2& directionLayout [[buffer(27)]],
#endif
                                uint index [[thread_position_in_grid]]) {
#if STEEL_FLOW_DIFFERENTIAL
    uint seed = index / directionLayout.x;
    index %= directionLayout.x;
    const uint vOffset = seed * P.dofCount, qOffset = seed * directionLayout.y;
    incomingVelocity += vOffset;
    q += qOffset;
    qd += vOffset;
    acceleration += vOffset;
    qStage += qOffset;
    vStage += vOffset;
    failed += seed * P.articulationCount;
    suggested += seed * P.articulationCount;
    initialQ += qOffset;
    positionVelocity += vOffset;
    forceVelocity += vOffset;
#endif
    uint art = active[2 * index];
    if (art >= P.articulationCount)
        return;
#if STEEL_FLOW_DIFFERENTIAL
    if (T_JT(T_AJS(art)) == JOINT_FREE) {
        worldCom += seed * P.bodyCount;
        jointS += 6 * vOffset;
        centroidalTargets += seed * P.articulationCount * 2;
    }
#endif
    int js = T_AJS(art), je = T_AJS(art + 1), ds = T_ADS(art), n = T_ADC(art);
    int cs = T_JQS(js), nc = T_JQS(je) - cs;
    bool predicting = FLOW_PREDICT;
    if (predicting && P.positionPhase == 2 && rowCount[3 * P.worldCount + active[2 * index + 1]] == 0)
        return;
    // u is the positional velocity; v is the terminal physical velocity.
    // With unforced acceleration a(q,w), the symmetric connection response is
    // B(u,v) = (a(u+v)-a(u)-a(v))/2. The ABA evaluates its bilinear terms with
    // the same inertia factors as a(u). Add half the angular u x v bracket for
    // space-angular joint coordinates. Then v^T M(q) v is preserved while
    // q follows u, and u == v reduces to the ordinary kinetic flow.
    bool transporting = false;
    if (!predicting)
        for (int d = 0; d < n; d++) {
            transporting = transporting || positionVelocity[ds+d] != qd[ds+d];
#if STEEL_FLOW_DIFFERENTIAL
            // At coincident rates the primal curves agree. Independent rate
            // variations still undergo parallel transport along the position path.
            transporting = transporting || positionVelocity[ds+d].tangent != qd[ds+d].tangent;
#endif
        }
    if (!predicting && T_JT(js) == JOINT_FREE) {
        // Targets belong to the force/contact clock before kinetic drift.
        // No convective bias belongs here: the kick excluded it already.
        FlowVector origin = worldCom[T_JC(js)].xyz;
        FlowVector4 subtree[STEEL_ABA_MAX_JOINTS];
        for (int j = js; j < je; j++) {
            int b = T_JC(j);
            subtree[j - js] = FlowVector4(mass[b] * (worldCom[b].xyz - origin), mass[b]);
        }
        for (int j = je - 1; j > js; j--)
            subtree[T_JA(j) - js] += subtree[j - js];
        const FlowVector4 centerMass = subtree[0];
        FlowVector initial = 0, force = 0, position = 0, terminal = 0;
        bool unconstrained = true;
        for (int j = js; j < je; j++)
            for (int d = T_JQD(j); d < T_JQD(j + 1); d++) {
                const device FlowScalar* s = jointS + 6 * d;
                FlowVector jac =
                    subtree[j - js].w * FlowVector(s[0], s[1], s[2]) + cross(FlowVector(s[3], s[4], s[5]), subtree[j - js].xyz);
                initial += jac * incomingVelocity[d];
                force += jac * forceVelocity[d];
                position += jac * positionVelocity[d];
                terminal += jac * qd[d];
                unconstrained = unconstrained && positionVelocity[d] == forceVelocity[d] && qd[d] == forceVelocity[d];
            }
        FlowVector displacement =
            unconstrained ? (P.dt * initial + steel_drag_time(P.linearDamping, P.dt) * (force - initial)) / centerMass.w
                          : P.dt * position / centerMass.w;
        centroidalTargets[2 * art] = FlowVector4(origin + centerMass.xyz / centerMass.w + displacement, centerMass.w);
        centroidalTargets[2 * art + 1] = FlowVector4(terminal, 0);
    }
    if (predicting) {
        for (int d = 0; d < n; d++)
            vStage[ds + d] = 0;
        int world = active[2 * index + 1];
        bool contact = false;
        for (int r = 0; r < rowCount[world]; r++) {
            if (!steel_curvature_row(rowType[world * MAX_ROWS + r]))
                continue;
            const device int* m = rowMeta + (world * MAX_ROWS + r) * 8;
            contact =
                (m[1] > 0 && m[0] < ds + n && m[0] + m[1] > ds) || (m[3] > 0 && m[2] < ds + n && m[2] + m[3] > ds);
            if (contact)
                break;
        }
        if (!contact)
            return;
    }

    if (failed[art]) {
        for (int d = 0; d < n; d++)
            acceleration[ds + d] = NAN;
        return;
    }
    FlowScalar travel = 0, radialTravel = 0;
    for (int j = js; j < je; j++) {
        int type = T_JT(j), start = T_JQD(j);
        if (type == JOINT_PRISMATIC) {
            int body = T_JC(j), parent = T_JP(j);
            if (parent < 0)
                continue; // Uniform root translation has no kinetic bias.
            FlowScalar radius = mass[body] > 0
                               ? sqrt(max(max(principal[body].x, principal[body].y), principal[body].z) / mass[body])
                               : 0;
            FlowVector arm =
                xp[j].p.xyz - com[parent].xyz
                + qrot(xp[j].q, axes[j].xyz * initialQ[T_JQS(j)] + qrot(qconj(xc[j].q), com[body].xyz - xc[j].p.xyz));
            radialTravel +=
                max(max(abs(qd[start]), abs(incomingVelocity[start])), predicting ? 0 : abs(positionVelocity[start]))
                / max(length(arm) + radius, 1e-4f);
            continue;
        }
        if (type == JOINT_FIXED)
            continue;
        if (type == JOINT_FREE)
            start += 3;
        for (int d = start; d < T_JQD(j + 1); d++)
            travel += max(max(abs(qd[d]), abs(incomingVelocity[d])), predicting ? 0 : abs(positionVelocity[d]));
    }
    // Pure translation has no kinetic bias. Otherwise require both small
    // angular travel and small relative slider travel: even slow rotation
    // changes when a slider changes its reflected inertia. Include predicted
    // speed so applied forces wake a stationary articulation.
    if (travel == 0 || P.dt * (travel + radialTravel) <= 1e-4f) {
        for (int d = 0; d < n; d++)
            acceleration[ds + d] = qd[ds + d];
        return;
    }
    FlowABAScratch abaScratch;
    FlowTransportScratch transportScratch;
    FlowScalar currentQ[STEEL_FLOW_COORDS], currentV[MAX_DOFS], raw[STEEL_FLOW_COORDS];
    FlowScalar kq[3 * STEEL_FLOW_COORDS], kv[3 * MAX_DOFS];
    FlowScalar currentT[MAX_DOFS], stageT[MAX_DOFS], kt[3 * MAX_DOFS];
    for (int c = 0; c < nc; c++) {
        currentQ[c] = initialQ[cs + c];
        raw[c] = currentQ[c];
    }
    for (int d = 0; d < n; d++) {
        currentV[d] = transporting ? positionVelocity[ds + d] : qd[ds + d];
        currentT[d] = qd[ds + d];
        stageT[d] = currentT[d];
        vStage[ds + d] = currentV[d];
    }
    steel_evaluate_flow_stage(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage, acceleration, art,
                              0, transporting, raw, stageT, kq, kv, kt, abaScratch, transportScratch);
    if (predicting) {
        FlowScalar defect = 0;
        for (int d = 0; d < n; d++)
            defect = max(defect, 0.5f * P.dt * P.dt * abs(kv[d]));
        bool local = P.dt * (travel + radialTravel) <= sqrt(tolerance) && defect <= 0.1f * tolerance;
        if (!local) {
            // The displacement integral weights acceleration by (h-t).
            // Sampling at h/3 preserves its constant and linear terms without
            // integrating another complete trajectory inside the contact solve.
            FlowScalar sample = P.dt / 3;
            for (int c = 0; c < nc; c++)
                raw[c] = currentQ[c] + sample * kq[c];
            for (int d = 0; d < n; d++)
                vStage[ds + d] = currentV[d] + sample * kv[d];
            steel_evaluate_flow_stage(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage,
                                      acceleration, art, 1, transporting, raw, stageT, kq, kv, kt, abaScratch,
                                      transportScratch);
        }
        for (int d = 0; d < n; d++)
            vStage[ds + d] = 0.5f * P.dt * kv[(local ? 0 : MAX_DOFS) + d];
        if (!local)
            for (int j = js; j < je; j++) {
                int type = T_JT(j);
                if (type != JOINT_BALL && type != JOINT_FREE)
                    continue;
                int d = T_JQD(j) - ds + (type == JOINT_FREE ? 3 : 0);
                FlowVector u = FlowVector(currentV[d], currentV[d + 1], currentV[d + 2]);
                FlowVector a = FlowVector(kv[d], kv[d + 1], kv[d + 2]);
                // Mean space-angular velocity is a rotation logarithm. Its first
                // Magnus commutator is -h^2 (u x a)/12.
                FlowVector bracket = -(P.dt * P.dt / 12) * cross(u, a);
                for (int k = 0; k < 3; k++)
                    vStage[ds + d + k] += bracket[k];
            }
        return;
    }
    uint evaluationCost = 1;
    uint work = evaluationCost;
    bool reusePredictor = false;
    FlowScalar remaining = P.dt, h = min(P.dt, suggested[art] > 0 ? suggested[art] : P.dt);
    // A cheap embedded Euler/Heun estimate pays only one additional evaluation
    // on rejection; the initial derivative is still the first adaptive stage.
    if (suggested[art] <= 0 || suggested[art] >= P.dt * 0.9f) {
        for (int c = 0; c < nc; c++)
            raw[c] = currentQ[c] + P.dt * kq[c];
        for (int d = 0; d < n; d++) {
            vStage[ds + d] = currentV[d] + P.dt * kv[d];
            if (transporting)
                stageT[d] = currentT[d] + P.dt * kt[d];
        }
        steel_evaluate_flow_stage(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage, acceleration,
                                  art, 1, transporting, raw, stageT, kq, kv, kt, abaScratch, transportScratch);
        work += evaluationCost;
        reusePredictor = true;
        FlowScalar budget = tolerance * min(1.0f, P.dt / 0.003f), error = 0;
        for (int c = 0; c < nc; c++) {
            FlowScalar value = currentQ[c] + 0.5f * P.dt * (kq[c] + kq[STEEL_FLOW_COORDS + c]);
            error = max(error, abs(0.5f * P.dt * (kq[STEEL_FLOW_COORDS + c] - kq[c])) / budget);
            if (!isfinite(value))
                error = INFINITY;
            raw[c] = value;
        }
        for (int d = 0; d < n; d++) {
            FlowScalar value = currentV[d] + 0.5f * P.dt * (kv[d] + kv[MAX_DOFS + d]);
            error = max(error, abs(0.5f * P.dt * (kv[MAX_DOFS + d] - kv[d]))
                                   / (budget * (1 + max(abs(currentV[d]), abs(value)))));
            if (!isfinite(value))
                error = INFINITY;
            vStage[ds + d] = value;
            if (transporting) {
                FlowScalar transported = currentT[d] + 0.5f * P.dt * (kt[d] + kt[MAX_DOFS + d]);
                error = max(error, abs(0.5f * P.dt * (kt[MAX_DOFS + d] - kt[d]))
                                       / (budget * (1 + max(abs(currentT[d]), abs(transported)))));
                if (!isfinite(transported))
                    error = INFINITY;
                stageT[d] = transported;
            }
        }
        if (error <= 1) {
            for (int c = 0; c < nc; c++)
                currentQ[c] = raw[c];
            for (int d = 0; d < n; d++) {
                currentV[d] = vStage[ds + d];
                if (transporting)
                    currentT[d] = stageT[d];
            }
            remaining = 0;
            suggested[art] = P.dt;
        }
    }
    while (remaining > P.dt * 1e-7f && work + 3 * evaluationCost <= 2048) {
        const FlowScalar proposed = h;
        h = min(h, remaining);
        for (int stage = (reusePredictor && h == P.dt ? 2 : 1); stage < 3; stage++) {
            for (int c = 0; c < nc; c++) {
                FlowScalar sum = 0;
                for (int k = 0; k < stage; k++)
                    sum += flowA[stage][k] * kq[k * STEEL_FLOW_COORDS + c];
                raw[c] = currentQ[c] + h * sum;
            }
            for (int d = 0; d < n; d++) {
                FlowScalar sum = 0;
                for (int k = 0; k < stage; k++)
                    sum += flowA[stage][k] * kv[k * MAX_DOFS + d];
                vStage[ds + d] = currentV[d] + h * sum;
                if (transporting) {
                    FlowScalar transported = 0;
                    for (int k = 0; k < stage; k++)
                        transported += flowA[stage][k] * kt[k * MAX_DOFS + d];
                    stageT[d] = currentT[d] + h * transported;
                }
            }
            steel_evaluate_flow_stage(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage,
                                      acceleration, art, stage, transporting, raw, stageT, kq, kv, kt, abaScratch,
                                      transportScratch);
            work += evaluationCost;
        }
        reusePredictor = false;
        for (int c = 0; c < nc; c++) {
            FlowScalar sum = 0;
            for (int k = 0; k < 3; k++)
                sum += flowB[k] * kq[k * STEEL_FLOW_COORDS + c];
            raw[c] = currentQ[c] + h * sum;
        }
        for (int d = 0; d < n; d++) {
            FlowScalar sum = 0;
            for (int k = 0; k < 3; k++)
                sum += flowB[k] * kv[k * MAX_DOFS + d];
            vStage[ds + d] = currentV[d] + h * sum;
            if (transporting) {
                FlowScalar transported = 0;
                for (int k = 0; k < 3; k++)
                    transported += flowB[k] * kt[k * MAX_DOFS + d];
                stageT[d] = currentT[d] + h * transported;
            }
        }
        FlowScalar error = 0;
        for (int c = 0; c < nc; c++) {
            FlowScalar sum = 0;
            for (int k = 1; k < 3; k++)
                sum += flowE[k] * (kq[k * STEEL_FLOW_COORDS + c] - kq[c]);
            error = max(error, abs(h * sum) / (0.1f * tolerance));
            if (!isfinite(raw[c]))
                error = INFINITY;
        }
        for (int d = 0; d < n; d++) {
            FlowScalar sum = 0;
            for (int k = 1; k < 3; k++)
                sum += flowE[k] * (kv[k * MAX_DOFS + d] - kv[d]);
            error = max(error, abs(h * sum) / (tolerance * (1 + max(abs(currentV[d]), abs(vStage[ds + d])))));
            if (!isfinite(vStage[ds + d]))
                error = INFINITY;
            if (transporting) {
                FlowScalar transported = 0;
                for (int k = 1; k < 3; k++)
                    transported += flowE[k] * (kt[k * MAX_DOFS + d] - kt[d]);
                error = max(error, abs(h * transported) / (tolerance * (1 + max(abs(currentT[d]), abs(stageT[d])))));
                if (!isfinite(stageT[d]))
                    error = INFINITY;
            }
        }
        FlowScalar factor = error > 0 ? clamp(0.9f * pow(error, -1.0f / 3), 0.2f, 2.0f) : 2;
        if (error <= 1) {
            for (int c = 0; c < nc; c++) {
                currentQ[c] = raw[c];
            }
            for (int d = 0; d < n; d++) {
                currentV[d] = vStage[ds + d];
                if (transporting)
                    currentT[d] = stageT[d];
            }
            remaining -= h;
            h *= factor;
            // A shortened final remainder is not an accuracy-driven rejection.
            // Preserve the proposal for the next physics step; its estimator
            // still rejects it if the force/contact update makes it too large.
            suggested[art] = remaining <= P.dt * 1e-7f ? max(proposed, h) : h;
            if (remaining > P.dt * 1e-7f) {
                steel_evaluate_flow_stage(P, topo, dofParams, xp, xc, axes, mass, principal, com, qStage, vStage,
                                          acceleration, art, 0, transporting, raw, stageT, kq, kv, kt, abaScratch,
                                          transportScratch);
                work += evaluationCost;
            }
        } else {
            h *= min(factor, 0.8f);
        }
        if (h < P.dt * 1e-7f)
            break;
    }
    if (remaining > P.dt * 1e-7f) {
        failed[art] = 1;
        for (int d = 0; d < n; d++)
            acceleration[ds + d] = NAN;
        return;
    }
    for (int c = 0; c < nc; c++)
        q[cs + c] = currentQ[c];
    for (int d = 0; d < n; d++)
        acceleration[ds + d] = transporting ? currentT[d] : currentV[d];
    for (int j = js; j < je; j++) {
        int t = T_JT(j);
        if (t != JOINT_BALL && t != JOINT_FREE)
            continue;
        int c = T_JQS(j) + (t == JOINT_FREE ? 3 : 0);
        FlowVector4 r = normalize(FlowVector4(q[c], q[c + 1], q[c + 2], q[c + 3]));
        for (int k = 0; k < 4; k++)
            q[c + k] = r[k];
    }
    for (int j = js; j < je; j++) {
        int t = T_JT(j), c = T_JQS(j), d = T_JQD(j);
        if (t == JOINT_FIXED)
            continue;
        if (t == JOINT_PRISMATIC || t == JOINT_REVOLUTE) {
            positionVelocity[d] = (q[c] - initialQ[c]) / P.dt;
            continue;
        }
        int qc = c + (t == JOINT_FREE ? 3 : 0), vd = d + (t == JOINT_FREE ? 3 : 0);
        FlowVector4 before = FlowVector4(initialQ[qc], initialQ[qc + 1], initialQ[qc + 2], initialQ[qc + 3]);
        FlowVector4 after = FlowVector4(q[qc], q[qc + 1], q[qc + 2], q[qc + 3]);
        FlowVector4 delta = normalize(qmul(after, qconj(before)));
        if (delta.w < 0)
            delta = -delta;
        FlowScalar sine = length(delta.xyz);
        FlowVector omega = delta.xyz * (sine > 1e-8f ? 2 * atan2(sine, delta.w) / (sine * P.dt) : 2 / P.dt);
        for (int k = 0; k < 3; k++)
            positionVelocity[vd + k] = omega[k];
        if (t == JOINT_FREE) {
            FlowVector arm = xpoint(xinv(xc[j]), com[T_JC(j)].xyz);
            FlowVector displacement = FlowVector(q[c] - initialQ[c], q[c + 1] - initialQ[c + 1], q[c + 2] - initialQ[c + 2])
                                  + qrot(after, arm) - qrot(before, arm);
            for (int k = 0; k < 3; k++)
                positionVelocity[d + k] = displacement[k] / P.dt;
        }
    }
}

kernel void steel_update_curvature_targets(constant Params& P [[buffer(0)]],
                                           const device int* meta [[buffer(1)]],
                                           device int* rows [[buffer(2)]],
                                           const device float* J [[buffer(3)]],
                                           const device float* delta [[buffer(4)]],
                                           device float* rhs [[buffer(5)]],
                                           constant float& sign [[buffer(6)]],
                                           device float* previous [[buffer(7)]],
                                           const device int* type [[buffer(8)]],
                                           uint world [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    if (world >= P.worldCount || rows[3 * P.worldCount + world] == 0)
        return;
    float error = 0;
    for (int row = int(lane); row < rows[world]; row += 32) {
        int tid = int(world) * MAX_ROWS + row;
        float value = 0;
        if (!steel_curvature_row(type[tid]))
            continue;
        for (int side = 0; side < 2; side++)
            for (int d = 0; d < meta[tid * 8 + side * 2 + 1]; d++)
                value += J[tid * ROW_STRIDE + side * BLOCK_DOFS + d] * delta[meta[tid * 8 + side * 2] + d];
        rhs[tid] += sign * value;
        if (sign < 0)
            previous[tid] = value;
        else if (type[tid] == ROW_CONTACT)
            error = max(error, P.dt * abs(value - previous[tid]));
    }
    error = simd_max(error);
    // This bounds a change in the linearized normal displacement, not the
    // physical contact stiffness. Completed geometry has independent gates.
    float budget = max(END_GAP_SLOP, min(1e-4f, 0.025f * P.contactMargin));
    if (sign > 0 && lane == 0)
        rows[3 * P.worldCount + world] = error > budget ? 1 : 0;
}

// Drive rows are a stable prefix and are frozen during terminal solving.
// Evaluate contact acceptance relative to that already-applied motor kick.
inline float steel_drive_response(int coordinate,
                                  uint world,
                                  int prefix,
                                  const device int* type,
                                  const device int* meta,
                                  const device float* Y,
                                  const device float* lambda) {
    float result = 0;
    for (int r = 0; r < prefix; r++) {
        int i = int(world) * MAX_ROWS + r;
        if (type[i] != ROW_DRIVE)
            continue;
        int d = coordinate - meta[i * 8];
        if (d >= 0 && d < meta[i * 8 + 1])
            result += Y[i * ROW_STRIDE + d] * lambda[i];
    }
    return result;
}

// Compare the saved impulse with the current solve's baseline: zero during
// position solving, the frozen motor kick during terminal solving. Rejecting
// stale history separates terminal relaxation from positional recovery.
// This changes initialization, not the
// contact law, friction cone, target velocity or authored motor effort.
kernel void steel_accept_warm_start(constant Params& P [[buffer(0)]],
                                    const device int* meta [[buffer(1)]],
                                    const device int* rows [[buffer(2)]],
                                    const device float* J [[buffer(3)]],
                                    device float* lambda [[buffer(4)]],
                                    const device int* type [[buffer(5)]],
                                    const device float* mu [[buffer(6)]],
                                    const device float* force [[buffer(7)]],
                                    device float* velocity [[buffer(8)]],
                                    const device float* rhs [[buffer(9)]],
                                    const device float* diag [[buffer(10)]],
                                    const device float* aux [[buffer(11)]],
                                    const device float* Y [[buffer(12)]],
#if STEEL_FLOW_DIFFERENTIAL
                                    device uint* rejected [[buffer(13)]],
#endif
                                    uint world [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
#if STEEL_FLOW_DIFFERENTIAL
    if (lane == 0 && world < P.worldCount) rejected[world] = 0;
#endif
    if (world >= P.worldCount || rows[world] == 0)
        return;
    bool terminal = P.velocityPass != 0;
    int prefix = 0;
    if (terminal)
        while (prefix < rows[world]) {
            int t = type[int(world) * MAX_ROWS + prefix];
            if (t != ROW_DRIVE && t != ROW_JOINT_LIMIT)
                break;
            prefix++;
        }
    float objective = 0;
    for (int r = int(lane); r < rows[world]; r += 32) {
        int i = int(world) * MAX_ROWS + r;
        if (terminal && type[i] == ROW_DRIVE) {
            // Only the drive/contact cross term remains after subtracting
            // the objective of the fixed motor kick. Its own work/compliance
            // cancels; it is not a new terminal actuator solve.
            float crossTerm = 0;
            for (int d = 0; d < meta[i * 8 + 1]; d++) {
                int k = meta[i * 8] + d;
                crossTerm += 0.5f * J[i * ROW_STRIDE + d]
                             * (velocity[k] - force[k] - steel_drive_response(k, world, prefix, type, meta, Y, lambda));
            }
            objective += lambda[i] * crossTerm;
            continue;
        }
        float value = rhs[i];
        for (int side = 0; side < 2; side++)
            for (int d = 0; d < meta[i * 8 + side * 2 + 1]; d++) {
                int k = meta[i * 8 + side * 2] + d;
                value += 0.5f * J[i * ROW_STRIDE + side * BLOCK_DOFS + d] * (force[k] + velocity[k]);
            }
        if (type[i] == ROW_DRIVE || steel_closure_row(type[i]))
            value += 0.5f * mu[i] * lambda[i];
        if (P.velocityPass == 0 && type[i] == ROW_CONTACT && P.contactRegularization > 0
            && (as_type<uint>(aux[i]) & CONTACT_HARD_TARGET) == 0)
            value += 0.5f * P.contactRegularization * max(diag[i] - P.cfm, 0.0f) * lambda[i];
        objective += lambda[i] * value;
    }
    objective = simd_sum(objective);
    if (objective <= 0)
        return;
#if STEEL_FLOW_DIFFERENTIAL
    if (lane == 0) rejected[world] = 1;
#endif
    for (int r = int(lane); r < rows[world]; r += 32) {
        int i = int(world) * MAX_ROWS + r;
        if (!terminal || type[i] != ROW_DRIVE)
            lambda[i] = 0;
    }
    int width = int(P.dofCount / P.worldCount), base = int(world) * width;
    for (int d = int(lane); d < width; d += 32)
        velocity[base + d] =
            force[base + d] + (terminal ? steel_drive_response(base + d, world, prefix, type, meta, Y, lambda) : 0);
}

// Every world with contact rows is checked once. Later checks and sweeps
// are retained only while the projected curvature update exceeds the budget.
kernel void steel_begin_contact_correction(constant Params& P [[buffer(0)]],
                                           device int* rows [[buffer(1)]],
                                           const device int* type [[buffer(2)]],
                                           uint world [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    if (world >= P.worldCount)
        return;
    bool contact = false;
    for (int r = int(lane); r < rows[world]; r += 32)
        contact = contact || type[int(world) * MAX_ROWS + r] == ROW_CONTACT;
    contact = simd_any(contact);
    if (lane == 0)
        rows[3 * P.worldCount + world] = contact ? 1 : 0;
}
