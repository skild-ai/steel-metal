// Evaluate cubature material responses and pull their gradients and tangents
// back through the reduced-coordinate deformation map.

enum SampleScratchWord {
    SampleBodyPosition = 0,
    SampleDeformationGradient = 3,
    SampleElasticStress = 12,
    SampleMaterialTangent = 21,
    SampleInertiaGradient = 102,
    SampleElasticEnergy = 105,
    SampleInertiaEnergy = 106,
    SampleCofactorFromIdentity = 120,
    SampleShearModulus = 130,
    SampleDeterminantModulus = 131,
    SampleDeterminantStress = 132,
    SampleVolumeWeight = 133,
    SampleNegativeModeCount = 134,
    SampleGradientForTangent = 152,
    SampleViscousStress = 164,
    SampleDampingEnergy = 173,
    SampleViscousShearModulus = 174,
    SampleViscousLambda = 175,
    SampleWeightedDamping = 176,
    SampleInvalid = 177,
    SampleProbePosition = 178,
};

static inline float viscousTangentEntry(threadgroup const float* pointScratch, int entry) {
    const int row = entry / 9, column = entry % 9, forceComponent = row / 3, forceAxis = row % 3,
              inputComponent = column / 3, inputAxis = column % 3;
    const float shearModulus = pointScratch[SampleViscousShearModulus], lameLambda = pointScratch[SampleViscousLambda],
                weightedDamping = pointScratch[SampleWeightedDamping];
    float tangentEntry = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const float strainDerivative =
            ((forceAxis == inputAxis ? pointScratch[SampleDeformationGradient + 3 * inputComponent + axis] : 0.0f)
             + (axis == inputAxis ? pointScratch[SampleDeformationGradient + 3 * inputComponent + forceAxis] : 0.0f))
            * 0.5f;
        tangentEntry +=
            pointScratch[SampleDeformationGradient + 3 * forceComponent + axis]
            * (2 * shearModulus * strainDerivative
               + (axis == forceAxis
                      ? lameLambda * pointScratch[SampleDeformationGradient + 3 * inputComponent + inputAxis]
                      : 0.0f));
    }
    return weightedDamping * tangentEntry;
}
// Evaluate positions only. Each lane maps one cubature sample or material probe.
static inline void evaluatePositionWork(device const int* modelIntegers,
                                        device const float* modelScalars,
                                        device const uint* instance,
                                        device const int* modelHeader,
                                        device const float* bodyState,
                                        device const float* scratch,
                                        uint firstPoint,
                                        device float* probeResults,
                                        device float* evaluationOutput,
                                        uint lane) {
    const int cubatureCount = modelHeader[ModelCubatureCount], coordinateCount = modelHeader[ModelCoordinateCount],
              modeCount = modelHeader[ModelModeCount], order = modelHeader[ModelQuadratureOrder];
    const MapContributionTables contributions = mapContributionTables(modelIntegers, modelScalars, modelHeader);
    const int point = int(firstPoint) + int(lane);
    if (point >= cubatureCount + modelHeader[ModelProbeCount])
        return;
    const int firstContribution = modelIntegers[modelHeader[ModelPointContributionOffsets] + point],
              contributionCount =
                  modelIntegers[modelHeader[ModelPointContributionOffsets] + point + 1] - firstContribution;
    const float3 restPoint = float3(modelScalars[modelHeader[ModelRestPositions] + 3 * point],
                                    modelScalars[modelHeader[ModelRestPositions] + 3 * point + 1],
                                    modelScalars[modelHeader[ModelRestPositions] + 3 * point + 2]);
    device const float *coordinates = bodyState + instance[InstanceCoordinates],
                       *committedFrame = bodyState + instance[InstanceCommittedFrame],
                       *placementScratch = scratch + instance[InstancePlacement];
    const int internalCoordinateCount = modelHeader[ModelInternalCoordinateCount];
    float3 rotationVector = float3(committedFrame[15], committedFrame[16], committedFrame[17]),
           translationIncrement = float3(0);
    if (modelHeader[ModelHasFreeFrame]) {
        rotationVector += float3(coordinates[internalCoordinateCount], coordinates[internalCoordinateCount + 1],
                                 coordinates[internalCoordinateCount + 2]);
        translationIncrement =
            float3(coordinates[internalCoordinateCount + 3], coordinates[internalCoordinateCount + 4],
                   coordinates[internalCoordinateCount + 5]);
    }
    const float3x3 committedRotation = float3x3(float3(committedFrame[0], committedFrame[3], committedFrame[6]),
                                                float3(committedFrame[1], committedFrame[4], committedFrame[7]),
                                                float3(committedFrame[2], committedFrame[5], committedFrame[8]));
    const float3 worldPoint = evaluateWorldPosition(
        contributions, firstContribution, contributionCount, restPoint, coordinates,
        modelIntegers + modelHeader[ModelNodeCoordinateIndices], modelIntegers + modelHeader[ModelClampedNodes],
        placementScratch, modelHeader[ModelModeCoordinateStart], modeCount, order, committedFrame, rotationVector,
        translationIncrement, committedRotation);
    device float* destination = point < cubatureCount
                                    ? evaluationOutput + instance[InstanceCubaturePositions] + 3 * point
                                    : probeResults + long(point - cubatureCount) * (3 + 3 * coordinateCount);
    destination[0] = worldPoint.x;
    destination[1] = worldPoint.y;
    destination[2] = worldPoint.z;
}
static inline void evaluateSampleWork(device const int* modelIntegers,
                                      device const float* modelScalars,
                                      device const uint* instanceTable,
                                      device const float* bodyState,
                                      device float* scratch,
                                      device const uint2* work,
                                      device const float* inertiaInputs,
                                      device float* probeResults,
                                      constant uint& mode,
                                      device float* evaluationOutput,
                                      constant uint& maxContributions,
                                      threadgroup float* threadgroupScratch,
                                      uint groupIndex,
                                      uint threadIndex) {
    const uint2 workItem = work[groupIndex];
    device const uint* instance = instanceTable + workItem.x * InstanceTableWords;

    device const int* modelHeader = modelIntegers + instance[InstanceModelOffset];
    const int cubatureCount = modelHeader[ModelCubatureCount], nodeCount = modelHeader[ModelNodeCount],
              internalCoordinateCount = modelHeader[ModelInternalCoordinateCount],
              modeCount = modelHeader[ModelModeCount], modeCoordinateStart = modelHeader[ModelModeCoordinateStart],
              coordinateCount = modelHeader[ModelCoordinateCount], order = modelHeader[ModelQuadratureOrder];
    const int point = int(workItem.y);
    const bool isProbe = point >= cubatureCount;
    const MapContributionTables contributions = mapContributionTables(modelIntegers, modelScalars, modelHeader);
    const uint materialTerms = instance[InstanceTerms];
    const float dampingPerStep = as_type<float>(instance[InstanceDampingPerStep]);
    device const float* coordinates = bodyState + instance[InstanceCoordinates];
    device const float* committedFrame = bodyState + instance[InstanceCommittedFrame];
    device const float* placementScratch = scratch + instance[InstancePlacement];
    device const int *pointContributionOffsets = modelIntegers + modelHeader[ModelPointContributionOffsets],
                     *skeletalCoordinateIndices = modelIntegers + modelHeader[ModelNodeCoordinateIndices],
                     *parentNodes = modelIntegers + modelHeader[ModelParentNodes];
    const int firstContribution = pointContributionOffsets[point],
              contributionCount = pointContributionOffsets[point + 1] - firstContribution;
    device const float* restPointData = modelScalars + modelHeader[ModelRestPositions] + 3 * point;
    // threadgroup memory, sized by the host for the largest pair count maxContributions: pointScratch 192 | negativeEigenmodes 96 | modalDerivativeRows 12 maxContributions | weightedMapRows 52 maxContributions | probeValueScratch 36 maxContributions
    threadgroup float* pointScratch =
        threadgroupScratch; // x 3 | F 9 | cubatureCount 9 | C 81 (21..101) | rx 3 (102) | W 105 | Ein 106 | JF dq 9 (107) | G9 9 (120) | mu kk sA w (130) | nrem (134)
    threadgroup float* negativeEigenmodes =
        threadgroupScratch + 192; // Up to nine rank-one terms, each with a 9-vector and a weighted eigenvalue.
    threadgroup float* modalDerivativeRows = threadgroupScratch + 288; // the chart sums, 12 localContribution pair
    threadgroup float* weightedMapRows =
        modalDerivativeRows
        + 12 * maxContributions; // localContribution pair's column coefficients: wG 36 | u 12 | blendWeight 4
    threadgroup float* probeValueScratch =
        weightedMapRows + 52 * maxContributions; // scratch for the probe's value-only map
    const int mapWorkStride = 84 + 21 * order;
    device const RestDual* mapWork =
        (device const RestDual*)(scratch + instance[InstanceMapWork]) + long(firstContribution) * mapWorkStride;
    const uint lane = threadIndex;
    // 1. each pair's column coefficients (placement applied): wG = w R deformedFrame (9 duals), u = blendWeight (displacement + restPoint) (3 duals), blendWeight
    // (13 tasks localContribution pair over the lanes: the nine wG, the three u, blendWeight)
    for (int taskIndex = int(lane); taskIndex < 13 * contributionCount; taskIndex += 32) {
        const int localContribution = taskIndex / 13, component = taskIndex % 13,
                  contribution = firstContribution + localContribution,
                  node = contributionNode(contributions, contribution);
        device const RestDual* contributionWork = mapWork + mapWorkStride * localContribution;
        threadgroup float* contributionRows = weightedMapRows + 52 * localContribution;
        device const float* restBlendData = contributionBlendWeight(contributions, contribution);
        const RestDual blendWeight = RestDual(restBlendData[0], restBlendData[1], restBlendData[2], restBlendData[3]);
        device const float* nodePlacement = placementScratch + PlacementNodePoses + 12 * node;
        if (component < 9) {
            const int row = component / 3, k = component % 3;
            RestDual g = constantDual(0);
            for (int b = 0; b < 3; ++b)
                g += nodePlacement[3 * row + b] * contributionWork[MapFrame + 3 * b + k];
            g = dualProduct(blendWeight, g);
            for (int t2 = 0; t2 < 4; ++t2)
                contributionRows[4 * (3 * row + k) + t2] = g[t2];
        } else if (component < 12) {
            const int k = component - 9;
            RestDual u =
                dualProduct(blendWeight, contributionWork[MapDisplacement + k]
                                             + RestDual(restPointData[k], float(k == 0), float(k == 1), float(k == 2)));
            for (int t2 = 0; t2 < 4; ++t2)
                contributionRows[36 + 4 * k + t2] = u[t2];
        } else
            for (int t2 = 0; t2 < 4; ++t2)
                contributionRows[48 + t2] = blendWeight[t2];
    }
    // x and F: x = restPoint + sum w (R (displacement + restPoint) + taskIndex - restPoint), F its restPoint-derivative
    if (lane < 12) {
        float value = lane < 3 ? restPointData[lane] : ((lane - 3) % 4 == 0 ? 1.0f : 0.0f);
        const int localContribution = lane < 3 ? int(lane) : int(lane - 3) / 3,
                  restAxis = lane < 3 ? -1 : int(lane - 3) % 3;
        for (int pa = 0; pa < contributionCount; ++pa) {
            const int contribution = firstContribution + pa, node = contributionNode(contributions, contribution);
            device const RestDual* contributionWork = mapWork + mapWorkStride * pa;
            device const float* restBlendData = contributionBlendWeight(contributions, contribution);
            const RestDual blendWeight =
                RestDual(restBlendData[0], restBlendData[1], restBlendData[2], restBlendData[3]);
            device const float* nodePlacement = placementScratch + PlacementNodePoses + 12 * node;
            RestDual full = RestDual(nodePlacement[9 + localContribution] - restPointData[localContribution],
                                     -float(localContribution == 0), -float(localContribution == 1),
                                     -float(localContribution == 2));
            for (int k = 0; k < 3; ++k)
                full += nodePlacement[3 * localContribution + k]
                        * (contributionWork[MapDisplacement + k]
                           + RestDual(restPointData[k], float(k == 0), float(k == 1), float(k == 2)));
            const RestDual w2 = dualProduct(blendWeight, full);
            value += restAxis < 0 ? w2.x : w2[1 + restAxis];
        }
        pointScratch[lane] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. the frame
    float3x3 currentRotation = loadRowMajorMatrix(placementScratch + PlacementRotation),
             rotationLeftJacobian = loadRowMajorMatrix(placementScratch + PlacementRotationJacobian);
    float3 rotationVector = float3(committedFrame[15], committedFrame[16], committedFrame[17]),
           translationIncrement = float3(0);
    if (modelHeader[ModelHasFreeFrame]) {
        rotationVector += float3(coordinates[internalCoordinateCount], coordinates[internalCoordinateCount + 1],
                                 coordinates[internalCoordinateCount + 2]);
        translationIncrement =
            float3(coordinates[internalCoordinateCount + 3], coordinates[internalCoordinateCount + 4],
                   coordinates[internalCoordinateCount + 5]);
    }
    float3x3 committedRotation = float3x3(float3(committedFrame[0], committedFrame[3], committedFrame[6]),
                                          float3(committedFrame[1], committedFrame[4], committedFrame[7]),
                                          float3(committedFrame[2], committedFrame[5], committedFrame[8]));
    const float3 bodyPosition = float3(pointScratch[SampleBodyPosition], pointScratch[SampleBodyPosition + 1],
                                       pointScratch[SampleBodyPosition + 2]),
                 rotatedBodyPosition = rotateBodyPoint(committedRotation, rotationVector, bodyPosition),
                 translationLow = float3(committedFrame[12], committedFrame[13], committedFrame[14]);
    device float* probeOutput =
        isProbe ? probeResults + long(point - cubatureCount) * (3 + 3 * coordinateCount) : nullptr;
    if (isProbe) {
        // the value-only map shared over the lanes - each pair's chart sum rows and quadrature values, then on lane 0 the pairs in order: the same
        // arithmetic as evaluateMaterialPosition's (one function each part), so the same arithmetic as the position-only pass
        threadgroup float* positionScratch =
            probeValueScratch; // modalDisplacement 3 contributionCount | quadrature values 3 contributionCount order
        const int tasksPerContribution = 3 + order;
        for (int taskIndex = int(lane); taskIndex < contributionCount * tasksPerContribution; taskIndex += 32) {
            const int localContribution = taskIndex / tasksPerContribution,
                      component = taskIndex % tasksPerContribution,
                      contribution = firstContribution + localContribution;
            if (component < 3)
                positionScratch[3 * localContribution + component] = evaluateModalComponent(
                    contributions, contribution, component, coordinates, modeCoordinateStart, modeCount);
            else {
                const float3 value =
                    evaluateCenterlineValue(contributions, contribution, component - 3, coordinates,
                                            skeletalCoordinateIndices, modelIntegers + modelHeader[ModelClampedNodes]);
                threadgroup float* contributionWork =
                    positionScratch + 3 * contributionCount + 3 * (localContribution * order + component - 3);
                contributionWork[0] = value.x;
                contributionWork[1] = value.y;
                contributionWork[2] = value.z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            const float3 restPoint = float3(restPointData[0], restPointData[1], restPointData[2]);
            float3 displacement = float3(0);
            for (int localContribution = 0; localContribution < contributionCount; ++localContribution) {
                float modalDisplacement[3] = {positionScratch[3 * localContribution],
                                              positionScratch[3 * localContribution + 1],
                                              positionScratch[3 * localContribution + 2]};
                float3 centerlineDisplacement = float3(0);
                for (int g = 0; g < order; ++g) {
                    threadgroup const float* contributionWork =
                        positionScratch + 3 * contributionCount + 3 * (localContribution * order + g);
                    centerlineDisplacement += float3(contributionWork[0], contributionWork[1], contributionWork[2]);
                }
                displacement += evaluateContributionValue(
                    contributions, firstContribution + localContribution, restPoint, modalDisplacement,
                    centerlineDisplacement, coordinates, skeletalCoordinateIndices,
                    modelIntegers + modelHeader[ModelClampedNodes], placementScratch);
            }
            const float3 probeWorldPosition = toWorldPosition(restPoint + displacement, committedFrame, rotationVector,
                                                              translationIncrement, committedRotation);
            pointScratch[SampleProbePosition] = probeWorldPosition.x;
            pointScratch[SampleProbePosition + 1] = probeWorldPosition.y;
            pointScratch[SampleProbePosition + 2] = probeWorldPosition.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 3)
            probeOutput[lane] = pointScratch[SampleProbePosition + lane];
    } else if (!isProbe && lane < 3)
        evaluationOutput[instance[InstanceCubaturePositions] + 3 * point + lane] =
            committedFrame[9 + lane] + translationLow[lane] + translationIncrement[lane] + rotatedBodyPosition[lane];
    const bool captureStartStrain = (mode & 16) != 0;
    const bool isVolumeSample = !isProbe;
    const bool hasInertia = !isProbe;
    const bool hasDamping = !isProbe && (materialTerms & MaterialDamping) != 0;
    // Material response: scalars and the PSD projection's removed rank-one parts on lane 0, the tangent's 81 entries over the lanes
    if (lane == 0)
        pointScratch[SampleInvalid] = 0.0f;
    if (lane == 0 && !isProbe) {
        float elasticEnergy = 0;
        int negativeModeCount = 0;
        if (isVolumeSample) {
            for (int e = 0; e < 9; ++e)
                pointScratch[SampleGradientForTangent + e] = pointScratch[SampleDeformationGradient + e];
            float deformationFromIdentity[9];
            for (int e = 0; e < 9; ++e)
                deformationFromIdentity[e] = pointScratch[SampleGradientForTangent + e] - ((e % 4 == 0) ? 1.0f : 0.0f);
            // Scale the reference material stiffness.
            const float stiffnessScale = as_type<float>(instance[InstanceStiffnessScale]) > 0.0f
                                             ? as_type<float>(instance[InstanceStiffnessScale])
                                             : 1.0f;
            const float shearModulus =
                            stiffnessScale * modelScalars[modelHeader[ModelMaterialCoefficients] + 2 * point],
                        determinantModulus =
                            stiffnessScale * modelScalars[modelHeader[ModelMaterialCoefficients] + 2 * point + 1]
                            + shearModulus,
                        volumeWeight = modelScalars[modelHeader[ModelCubatureWeights] + point];
            const float trace = deformationFromIdentity[0] + deformationFromIdentity[4] + deformationFromIdentity[8];
            float squaredNorm = 0;
            for (int e = 0; e < 9; ++e)
                squaredNorm += deformationFromIdentity[e] * deformationFromIdentity[e];
            const float secondInvariant = 0.5f
                                          * (trace * trace
                                             - (deformationFromIdentity[0] * deformationFromIdentity[0]
                                                + deformationFromIdentity[4] * deformationFromIdentity[4]
                                                + deformationFromIdentity[8] * deformationFromIdentity[8]
                                                + 2.0f
                                                      * (deformationFromIdentity[1] * deformationFromIdentity[3]
                                                         + deformationFromIdentity[2] * deformationFromIdentity[6]
                                                         + deformationFromIdentity[5] * deformationFromIdentity[7])));
            const float thirdInvariant = deformationFromIdentity[0]
                                             * (deformationFromIdentity[4] * deformationFromIdentity[8]
                                                - deformationFromIdentity[5] * deformationFromIdentity[7])
                                         - deformationFromIdentity[1]
                                               * (deformationFromIdentity[3] * deformationFromIdentity[8]
                                                  - deformationFromIdentity[5] * deformationFromIdentity[6])
                                         + deformationFromIdentity[2]
                                               * (deformationFromIdentity[3] * deformationFromIdentity[7]
                                                  - deformationFromIdentity[4] * deformationFromIdentity[6]);
            const float determinantMinusOne = trace + secondInvariant + thirdInvariant;
            elasticEnergy = volumeWeight
                            * (shearModulus * (0.5f * squaredNorm - secondInvariant - thirdInvariant)
                               + 0.5f * determinantModulus * determinantMinusOne * determinantMinusOne);
            float deformationCofactor[9], cofactorFromIdentity[9], deformationGradient[9];
            deformationCofactor[0] = deformationFromIdentity[4] * deformationFromIdentity[8]
                                     - deformationFromIdentity[5] * deformationFromIdentity[7];
            deformationCofactor[1] = deformationFromIdentity[5] * deformationFromIdentity[6]
                                     - deformationFromIdentity[3] * deformationFromIdentity[8];
            deformationCofactor[2] = deformationFromIdentity[3] * deformationFromIdentity[7]
                                     - deformationFromIdentity[4] * deformationFromIdentity[6];
            deformationCofactor[3] = deformationFromIdentity[2] * deformationFromIdentity[7]
                                     - deformationFromIdentity[1] * deformationFromIdentity[8];
            deformationCofactor[4] = deformationFromIdentity[0] * deformationFromIdentity[8]
                                     - deformationFromIdentity[2] * deformationFromIdentity[6];
            deformationCofactor[5] = deformationFromIdentity[1] * deformationFromIdentity[6]
                                     - deformationFromIdentity[0] * deformationFromIdentity[7];
            deformationCofactor[6] = deformationFromIdentity[1] * deformationFromIdentity[5]
                                     - deformationFromIdentity[2] * deformationFromIdentity[4];
            deformationCofactor[7] = deformationFromIdentity[2] * deformationFromIdentity[3]
                                     - deformationFromIdentity[0] * deformationFromIdentity[5];
            deformationCofactor[8] = deformationFromIdentity[0] * deformationFromIdentity[4]
                                     - deformationFromIdentity[1] * deformationFromIdentity[3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    cofactorFromIdentity[3 * i + j] =
                        (i == j ? trace : 0.0f) - deformationFromIdentity[3 * j + i] + deformationCofactor[3 * i + j];
                    deformationGradient[3 * i + j] = pointScratch[SampleGradientForTangent + 3 * i + j];
                }
            for (int e = 0; e < 9; ++e) {
                pointScratch[SampleElasticStress + e] =
                    volumeWeight
                    * (shearModulus * (deformationFromIdentity[e] - cofactorFromIdentity[e])
                       + determinantModulus * determinantMinusOne
                             * ((e % 4 == 0 ? 1.0f : 0.0f) + cofactorFromIdentity[e]));
                pointScratch[SampleCofactorFromIdentity + e] = cofactorFromIdentity[e];
            }
            const float determinantStress = determinantModulus * determinantMinusOne - shearModulus;
            pointScratch[SampleShearModulus] = shearModulus;
            pointScratch[SampleDeterminantModulus] = determinantModulus;
            pointScratch[SampleDeterminantStress] = determinantStress;
            pointScratch[SampleVolumeWeight] = volumeWeight;
            if (materialTerms
                & MaterialProjectTangent) { // (the projection changes the tangent alone: a gradient/energy-only evaluation has no use for instance)
                float rightCauchyGreen[9], rightEigenvectors[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        rightCauchyGreen[3 * i + j] = deformationGradient[i] * deformationGradient[j]
                                                      + deformationGradient[3 + i] * deformationGradient[3 + j]
                                                      + deformationGradient[6 + i] * deformationGradient[6 + j];
                for (int sweep = 0; sweep < 8; ++sweep) {
                    float off = rightCauchyGreen[1] * rightCauchyGreen[1] + rightCauchyGreen[2] * rightCauchyGreen[2]
                                + rightCauchyGreen[5] * rightCauchyGreen[5],
                          squaredFrobeniusNorm = rightCauchyGreen[0] * rightCauchyGreen[0]
                                                 + rightCauchyGreen[4] * rightCauchyGreen[4]
                                                 + rightCauchyGreen[8] * rightCauchyGreen[8] + 2 * off;
                    if (off <= 1e-13f * squaredFrobeniusNorm)
                        break;
                    for (int pq = 0; pq < 3; ++pq) {
                        int pp = pq / 2, qq = pq == 0 ? 1 : 2;
                        float offDiagonal = rightCauchyGreen[pp * 3 + qq];
                        if (fabs(offDiagonal) <= 1e-30f)
                            continue;
                        float th = 0.5f * (rightCauchyGreen[qq * 4] - rightCauchyGreen[pp * 4]) / offDiagonal,
                              t = (th >= 0 ? 1.0f : -1.0f) / (fabs(th) + sqrt(th * th + 1.0f)),
                              jacobiCosine = rsqrt(t * t + 1.0f), jacobiSine = t * jacobiCosine;
                        for (int r = 0; r < 3; ++r) {
                            float arp = rightCauchyGreen[r * 3 + pp], arq = rightCauchyGreen[r * 3 + qq];
                            rightCauchyGreen[r * 3 + pp] = jacobiCosine * arp - jacobiSine * arq;
                            rightCauchyGreen[r * 3 + qq] = jacobiSine * arp + jacobiCosine * arq;
                        }
                        for (int r = 0; r < 3; ++r) {
                            float apr = rightCauchyGreen[pp * 3 + r], aqr = rightCauchyGreen[qq * 3 + r];
                            rightCauchyGreen[pp * 3 + r] = jacobiCosine * apr - jacobiSine * aqr;
                            rightCauchyGreen[qq * 3 + r] = jacobiSine * apr + jacobiCosine * aqr;
                        }
                        for (int r = 0; r < 3; ++r) {
                            float vrp = rightEigenvectors[r * 3 + pp], vrq = rightEigenvectors[r * 3 + qq];
                            rightEigenvectors[r * 3 + pp] = jacobiCosine * vrp - jacobiSine * vrq;
                            rightEigenvectors[r * 3 + qq] = jacobiSine * vrp + jacobiCosine * vrq;
                        }
                    }
                }
                float rightEigenvalues[3] = {rightCauchyGreen[0], rightCauchyGreen[4], rightCauchyGreen[8]};
                float3 rightDirections[3] = {float3(rightEigenvectors[0], rightEigenvectors[3], rightEigenvectors[6]),
                                             float3(rightEigenvectors[1], rightEigenvectors[4], rightEigenvectors[7]),
                                             float3(rightEigenvectors[2], rightEigenvectors[5], rightEigenvectors[8])};
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 2 - i; ++j)
                        if (rightEigenvalues[j] < rightEigenvalues[j + 1]) {
                            float te = rightEigenvalues[j];
                            rightEigenvalues[j] = rightEigenvalues[j + 1];
                            rightEigenvalues[j + 1] = te;
                            float3 tv = rightDirections[j];
                            rightDirections[j] = rightDirections[j + 1];
                            rightDirections[j + 1] = tv;
                        }
                if (dot(cross(rightDirections[0], rightDirections[1]), rightDirections[2]) < 0)
                    rightDirections[2] = -rightDirections[2];
                float3x3 gradientMatrix =
                    float3x3(float3(deformationGradient[0], deformationGradient[3], deformationGradient[6]),
                             float3(deformationGradient[1], deformationGradient[4], deformationGradient[7]),
                             float3(deformationGradient[2], deformationGradient[5], deformationGradient[8]));
                float3 firstDirection = gradientMatrix * rightDirections[0];
                float firstLength = length(firstDirection);
                float3 leftDirection0 = firstLength > 1e-30f ? firstDirection / firstLength : rightDirections[0];
                float3 secondDirection = gradientMatrix * rightDirections[1];
                secondDirection -= dot(leftDirection0, secondDirection) * leftDirection0;
                float secondLength = length(secondDirection);
                float3 leftDirection1;
                if (secondLength > 1e-6f * firstLength && secondLength > 1e-30f)
                    leftDirection1 = secondDirection / secondLength;
                else {
                    float3 ax =
                        fabs(leftDirection0.x) < fabs(leftDirection0.y)
                            ? (fabs(leftDirection0.x) < fabs(leftDirection0.z) ? float3(1, 0, 0) : float3(0, 0, 1))
                            : (fabs(leftDirection0.y) < fabs(leftDirection0.z) ? float3(0, 1, 0) : float3(0, 0, 1));
                    leftDirection1 = normalize(cross(leftDirection0, ax));
                }
                float3 leftDirections[3] = {leftDirection0, leftDirection1, cross(leftDirection0, leftDirection1)};
                float signedStretches[3] = {dot(leftDirections[0], gradientMatrix * rightDirections[0]),
                                            dot(leftDirections[1], gradientMatrix * rightDirections[1]),
                                            dot(leftDirections[2], gradientMatrix * rightDirections[2])};
                const float inverseSqrtTwo = 0.70710678118654752f;
                const int firstStretchIndex[3] = {0, 1, 0}, secondStretchIndex[3] = {1, 2, 2},
                          otherStretchIndex[3] = {2, 0, 1};
                for (int mm = 0; mm < 3; ++mm) {
                    int pa = firstStretchIndex[mm], pb = secondStretchIndex[mm], pc = otherStretchIndex[mm];
                    float symmetricEigenvalue = shearModulus - determinantStress * signedStretches[pc],
                          antisymmetricEigenvalue = shearModulus + determinantStress * signedStretches[pc];
                    for (int sgn = 0; sgn < 2; ++sgn) {
                        float eigenvalue = sgn == 0 ? symmetricEigenvalue : antisymmetricEigenvalue;
                        if (!(eigenvalue < 0))
                            continue;
                        float signScale = sgn == 0 ? inverseSqrtTwo : -inverseSqrtTwo;
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j)
                                negativeEigenmodes[10 * negativeModeCount + 3 * i + j] =
                                    inverseSqrtTwo * leftDirections[pa][i] * rightDirections[pb][j]
                                    + signScale * leftDirections[pb][i] * rightDirections[pa][j];
                        negativeEigenmodes[10 * negativeModeCount + 9] = volumeWeight * eigenvalue;
                        negativeModeCount++;
                    }
                }
                float cofactor0 = signedStretches[1] * signedStretches[2],
                      cofactor1 = signedStretches[0] * signedStretches[2],
                      cofactor2 = signedStretches[0] * signedStretches[1];
                float stretchTangent[9] = {
                    shearModulus + determinantModulus * cofactor0 * cofactor0,
                    determinantModulus * cofactor0 * cofactor1 + determinantStress * signedStretches[2],
                    determinantModulus * cofactor0 * cofactor2 + determinantStress * signedStretches[1],
                    determinantModulus * cofactor0 * cofactor1 + determinantStress * signedStretches[2],
                    shearModulus + determinantModulus * cofactor1 * cofactor1,
                    determinantModulus * cofactor1 * cofactor2 + determinantStress * signedStretches[0],
                    determinantModulus * cofactor0 * cofactor2 + determinantStress * signedStretches[1],
                    determinantModulus * cofactor1 * cofactor2 + determinantStress * signedStretches[0],
                    shearModulus + determinantModulus * cofactor2 * cofactor2};
                float stretchEigenvectors[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (int sweep = 0; sweep < 8; ++sweep) {
                    float off = stretchTangent[1] * stretchTangent[1] + stretchTangent[2] * stretchTangent[2]
                                + stretchTangent[5] * stretchTangent[5],
                          squaredFrobeniusNorm = stretchTangent[0] * stretchTangent[0]
                                                 + stretchTangent[4] * stretchTangent[4]
                                                 + stretchTangent[8] * stretchTangent[8] + 2 * off;
                    if (off <= 1e-13f * squaredFrobeniusNorm)
                        break;
                    for (int pq = 0; pq < 3; ++pq) {
                        int pp = pq / 2, qq = pq == 0 ? 1 : 2;
                        float offDiagonal = stretchTangent[pp * 3 + qq];
                        if (fabs(offDiagonal) <= 1e-30f)
                            continue;
                        float th = 0.5f * (stretchTangent[qq * 4] - stretchTangent[pp * 4]) / offDiagonal,
                              t = (th >= 0 ? 1.0f : -1.0f) / (fabs(th) + sqrt(th * th + 1.0f)),
                              jacobiCosine = rsqrt(t * t + 1.0f), jacobiSine = t * jacobiCosine;
                        for (int r = 0; r < 3; ++r) {
                            float arp = stretchTangent[r * 3 + pp], arq = stretchTangent[r * 3 + qq];
                            stretchTangent[r * 3 + pp] = jacobiCosine * arp - jacobiSine * arq;
                            stretchTangent[r * 3 + qq] = jacobiSine * arp + jacobiCosine * arq;
                        }
                        for (int r = 0; r < 3; ++r) {
                            float apr = stretchTangent[pp * 3 + r], aqr = stretchTangent[qq * 3 + r];
                            stretchTangent[pp * 3 + r] = jacobiCosine * apr - jacobiSine * aqr;
                            stretchTangent[qq * 3 + r] = jacobiSine * apr + jacobiCosine * aqr;
                        }
                        for (int r = 0; r < 3; ++r) {
                            float vrp = stretchEigenvectors[r * 3 + pp], vrq = stretchEigenvectors[r * 3 + qq];
                            stretchEigenvectors[r * 3 + pp] = jacobiCosine * vrp - jacobiSine * vrq;
                            stretchEigenvectors[r * 3 + qq] = jacobiSine * vrp + jacobiCosine * vrq;
                        }
                    }
                }
                for (int t = 0; t < 3; ++t) {
                    float eigenvalue = stretchTangent[4 * t];
                    if (!(eigenvalue < 0))
                        continue;
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j)
                            negativeEigenmodes[10 * negativeModeCount + 3 * i + j] =
                                stretchEigenvectors[t] * leftDirections[0][i] * rightDirections[0][j]
                                + stretchEigenvectors[3 + t] * leftDirections[1][i] * rightDirections[1][j]
                                + stretchEigenvectors[6 + t] * leftDirections[2][i] * rightDirections[2][j];
                    negativeEigenmodes[10 * negativeModeCount + 9] = volumeWeight * eigenvalue;
                    negativeModeCount++;
                }
            }
        } else {
            for (int e = 12; e < 21; ++e)
                pointScratch[e] = 0.0f; // (Initialize stress before the finite-value check.)
        }
        // Kelvin–Voigt damping measures the Green strain change from the substep start.
        float dampingEnergy = 0;
        if (hasDamping) {
            const float stiffnessScale = as_type<float>(instance[InstanceStiffnessScale]) > 0.0f
                                             ? as_type<float>(instance[InstanceStiffnessScale])
                                             : 1.0f;
            const float shearModulus =
                            stiffnessScale * modelScalars[modelHeader[ModelMaterialCoefficients] + 2 * point],
                        lameLambda =
                            stiffnessScale * modelScalars[modelHeader[ModelMaterialCoefficients] + 2 * point + 1],
                        volumeWeight = modelScalars[modelHeader[ModelCubatureWeights] + point];
            float greenStrain[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    float component = 0;
                    for (int k = 0; k < 3; ++k)
                        component += pointScratch[SampleDeformationGradient + 3 * k + a]
                                     * pointScratch[SampleDeformationGradient + 3 * k + b];
                    greenStrain[3 * a + b] = 0.5f * (component - (a == b ? 1.0f : 0.0f));
                }
            device float* startStrain = scratch + instance[InstanceGreenStrain] + 9 * point;
            if (captureStartStrain || scratch[instance[InstanceGreenStrain] + 9 * cubatureCount] > 0.5f)
                for (int e = 0; e < 9; ++e)
                    startStrain[e] = greenStrain[e];
            float strainChange[9], squaredNorm = 0, trace = 0;
            for (int e = 0; e < 9; ++e) {
                strainChange[e] = greenStrain[e] - startStrain[e];
                squaredNorm += strainChange[e] * strainChange[e];
            }
            trace = strainChange[0] + strainChange[4] + strainChange[8];
            dampingEnergy =
                volumeWeight * dampingPerStep * (shearModulus * squaredNorm + 0.5f * lameLambda * trace * trace);
            float viscousSecondPiola[9];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                    viscousSecondPiola[3 * a + b] =
                        dampingPerStep
                        * (2 * shearModulus * strainChange[3 * a + b] + (a == b ? lameLambda * trace : 0.0f));
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    float component = 0;
                    for (int k = 0; k < 3; ++k)
                        component +=
                            pointScratch[SampleDeformationGradient + 3 * a + k] * viscousSecondPiola[3 * k + b];
                    pointScratch[SampleViscousStress + 3 * a + b] = volumeWeight * component;
                }
            pointScratch[SampleViscousShearModulus] = shearModulus;
            pointScratch[SampleViscousLambda] = lameLambda;
            pointScratch[SampleWeightedDamping] = volumeWeight * dampingPerStep;
        }
        pointScratch[SampleDampingEnergy] = dampingEnergy;
        float inertiaEnergy = 0;
        if (hasInertia) {
            const float inertialStiffness = inertiaInputs[instance[InstanceInertiaStiffness] + point];
            device const float *inertiaTarget = inertiaInputs + instance[InstanceInertiaTarget] + 3 * point,
                               *appliedForce = inertiaInputs + instance[InstanceAppliedForce] + 3 * point;
            for (int a = 0; a < 3; ++a) {
                const float relativeWorldPosition =
                                rotatedBodyPosition[a] + translationLow[a] + translationIncrement[a],
                            d = relativeWorldPosition - inertiaTarget[a];
                inertiaEnergy += 0.5f * inertialStiffness * d * d - appliedForce[a] * relativeWorldPosition;
                pointScratch[SampleInertiaGradient + a] = inertialStiffness * d - appliedForce[a];
            }
        }
        pointScratch[SampleElasticEnergy] = (materialTerms & MaterialElastic) ? elasticEnergy : 0.0f;
        pointScratch[SampleInertiaEnergy] = inertiaEnergy;
        pointScratch[SampleNegativeModeCount] = float(negativeModeCount);
        // stability: a point whose x, F or material values are not finite contributes nothing (H, g, E stay finite) and is counted (evaluationOutput[3])
        {
            float finiteCheck = elasticEnergy + inertiaEnergy + pointScratch[SampleDampingEnergy];
            for (int e = 0; e < 12; ++e)
                finiteCheck += pointScratch[e];
            for (int e = 12; e < 21; ++e)
                finiteCheck += pointScratch[e];
            if (hasDamping)
                for (int e = 164; e < 173; ++e)
                    finiteCheck += pointScratch[e];
            for (int e = 102; e < 105; ++e)
                finiteCheck += hasInertia ? pointScratch[e] : 0.0f;
            const bool invalidSample = !isfinite(finiteCheck);
            pointScratch[SampleInvalid] = invalidSample ? 1.0f : 0.0f;
            if (invalidSample) {
                for (int e = 12; e < 21; ++e)
                    pointScratch[e] = 0;
                for (int e = 102; e < 107; ++e)
                    pointScratch[e] = 0;
                for (int e = 164; e < 174; ++e)
                    pointScratch[e] = 0;
                pointScratch[SampleNegativeModeCount] = 0;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    threadgroup float* materialTangent = pointScratch + SampleMaterialTangent;
    if (isVolumeSample) {
        const float shearModulus = pointScratch[SampleShearModulus],
                    determinantModulus = pointScratch[SampleDeterminantModulus],
                    determinantStress = pointScratch[SampleDeterminantStress],
                    volumeWeight = pointScratch[SampleVolumeWeight];
        const int negativeModeCount = int(pointScratch[SampleNegativeModeCount]);
        for (int e = int(lane); e < 81; e += 32) {
            const int r = e / 9, column = e % 9, i = r / 3, j = r % 3, k = column / 3, l = column % 3;
            float determinantHessianEntry = 0;
            if (k != i && l != j) {
                const int n = 3 - i - k, qq = 3 - j - l;
                determinantHessianEntry = float((i - k) * (k - n) * (n - i)) * 0.5f
                                          * float((j - l) * (l - qq) * (qq - j)) * 0.5f
                                          * pointScratch[SampleGradientForTangent + 3 * n + qq];
            }
            float v = volumeWeight
                      * ((i == k && j == l ? shearModulus : 0.0f)
                         + determinantModulus
                               * ((i == j ? 1.0f : 0.0f) + pointScratch[SampleCofactorFromIdentity + 3 * i + j])
                               * ((k == l ? 1.0f : 0.0f) + pointScratch[SampleCofactorFromIdentity + 3 * k + l])
                         + determinantStress * determinantHessianEntry);
            for (int t = 0; t < negativeModeCount; ++t)
                v -= negativeEigenmodes[10 * t + 9] * negativeEigenmodes[10 * t + r]
                     * negativeEigenmodes[10 * t + column];
            if (hasDamping)
                v += viscousTangentEntry(pointScratch, e);
            materialTangent[e] = pointScratch[SampleInvalid] > 0.5f ? 0.0f : v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // 5. the Jacobian rows, one lane localContribution column
    const float3x3 rotationColumns = pointRotationJacobian(rotatedBodyPosition, rotationLeftJacobian);
    const int jacobianStride = int(instance[InstanceJacobianStride]),
              productStride = int(instance[InstanceProductStride]);
    const int sortedSampleRow =
        isProbe ? 0
                : modelIntegers[modelHeader[ModelSortedCubatureRows]
                                + point]; // the cubature row order follows the Jacobian sparsity pattern
    device float *jacobianRows = scratch + instance[InstanceJacobian] + long(12 * sortedSampleRow) * jacobianStride,
                 *productRows =
                     scratch + instance[InstanceWeightedJacobian] + long(12 * sortedSampleRow) * productStride;
    const float inertialStiffness = hasInertia ? inertiaInputs[instance[InstanceInertiaStiffness] + point]
                                               : 0.0f; // (materialTangent holds the elastic and the viscous tangent)
    const ulong pointNodeMask =
        isProbe ? 0ul
                : (ulong(uint(modelIntegers[modelHeader[ModelPointNodeMask] + 2 * point]))
                   | (ulong(uint(modelIntegers[modelHeader[ModelPointNodeMask] + 2 * point + 1])) << 32));
    device const int* coordinateNodes = modelIntegers + modelHeader[ModelCoordinateNodes];
    for (int j = int(lane); j < coordinateCount; j += 32) {
        // A node outside this point’s ancestor mask contributes a zero column.
        if (!isProbe && j < internalCoordinateCount) {
            const int coordinateNode = coordinateNodes[j];
            if (coordinateNode >= 0 && !((pointNodeMask >> coordinateNode) & 1))
                continue;
        }
        float jacobianColumn[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (j < internalCoordinateCount) {
            for (int localContribution = 0; localContribution < contributionCount; ++localContribution) {
                const int contribution = firstContribution + localContribution,
                          node = contributionNode(contributions, contribution);
                threadgroup const float* contributionRows = weightedMapRows + 52 * localContribution;
                const int skeletalSlot = findSkeletalCoordinateSlot(skeletalCoordinateIndices, node, j);
                if (skeletalSlot >= 0) {
                    // the own skeleton column: w R dt_s (x rows) and its X-derivative (F rows)
                    device const RestDual* contributionWork = mapWork + mapWorkStride * localContribution;
                    device const float* nodePlacement = placementScratch + PlacementNodePoses + 12 * node;
                    const RestDual blendWeight = RestDual(contributionRows[48], contributionRows[49],
                                                          contributionRows[50], contributionRows[51]);
                    for (int row = 0; row < 3; ++row) {
                        RestDual v = constantDual(0);
                        for (int k = 0; k < 3; ++k)
                            v += nodePlacement[3 * row + k]
                                 * contributionWork[MapSkeletalDerivatives + 3 * skeletalSlot + k];
                        jacobianColumn[row] += blendWeight.x * v.x;
                        for (int restAxis = 0; restAxis < 3; ++restAxis)
                            jacobianColumn[3 + 3 * row + restAxis] +=
                                blendWeight[1 + restAxis] * v.x + blendWeight.x * v[1 + restAxis];
                    }
                }
                const int modeIndex = j - modeCoordinateStart;
                if (modeIndex >= 0 && modeIndex < modeCount) {
                    device const float* chartBasisColumn =
                        contributionChartBasis(contributions, contribution) + modeIndex;
                    float chartBasisEntries[12];
                    for (int r = 0; r < 12; ++r)
                        chartBasisEntries[r] = chartBasisColumn[long(r) * modeCount];
                    for (int row = 0; row < 3; ++row)
                        for (int k = 0; k < 3; ++k) {
                            threadgroup const float* weightedFrameEntry = contributionRows + 4 * (3 * row + k);
                            jacobianColumn[row] += weightedFrameEntry[0] * chartBasisEntries[k];
                            for (int restAxis = 0; restAxis < 3; ++restAxis)
                                jacobianColumn[3 + 3 * row + restAxis] +=
                                    weightedFrameEntry[1 + restAxis] * chartBasisEntries[k]
                                    + weightedFrameEntry[0] * chartBasisEntries[3 * (1 + restAxis) + k];
                        }
                }
                if (parentNodes[node] >= 0) {
                    device const float* nodeJacobianColumn =
                        placementScratch + PlacementNodePoses + 12 * nodeCount + long(node) * 12 * coordinateCount + j;
                    float placementDerivative[12];
                    for (int r = 0; r < 12; ++r)
                        placementDerivative[r] = nodeJacobianColumn[long(r) * coordinateCount];
                    for (int row = 0; row < 3; ++row) {
                        float v = contributionRows[48] * placementDerivative[9 + row];
                        for (int k = 0; k < 3; ++k)
                            v += contributionRows[36 + 4 * k] * placementDerivative[3 * row + k];
                        jacobianColumn[row] += v;
                        for (int restAxis = 0; restAxis < 3; ++restAxis) {
                            float vf = contributionRows[49 + restAxis] * placementDerivative[9 + row];
                            for (int k = 0; k < 3; ++k)
                                vf += contributionRows[36 + 4 * k + 1 + restAxis] * placementDerivative[3 * row + k];
                            jacobianColumn[3 + 3 * row + restAxis] += vf;
                        }
                    }
                }
            }
            const float3 worldPositionDerivative =
                currentRotation * float3(jacobianColumn[0], jacobianColumn[1], jacobianColumn[2]);
            jacobianColumn[0] = worldPositionDerivative.x;
            jacobianColumn[1] = worldPositionDerivative.y;
            jacobianColumn[2] = worldPositionDerivative.z;
        } else {
            const int k = j - internalCoordinateCount;
            if (k < 3) {
                jacobianColumn[0] = rotationColumns[k][0];
                jacobianColumn[1] = rotationColumns[k][1];
                jacobianColumn[2] = rotationColumns[k][2];
            } else
                jacobianColumn[k - 3] = 1.0f;
        }
        if (!isProbe) {
            float finiteCheck = 0;
            for (int r = 0; r < 12; ++r)
                finiteCheck += jacobianColumn[r];
            if (pointScratch[SampleInvalid] > 0.5f || !isfinite(finiteCheck))
                for (int r = 0; r < 12; ++r)
                    jacobianColumn[r] = 0.0f;
        }
        if (!isProbe) {
            for (int r = 0; r < 12; ++r)
                jacobianRows[long(r) * jacobianStride + j] = jacobianColumn[r];
            for (int r = 0; r < 3; ++r)
                productRows[long(r) * productStride + j] = inertialStiffness * jacobianColumn[r];
            for (int r = 0; r < 9; ++r) {
                float v = 0;
                for (int c = 0; c < 9; ++c)
                    v += materialTangent[9 * r + c] * jacobianColumn[3 + c];
                productRows[long(3 + r) * productStride + j] = v;
            }
        } else {
            for (int r = 0; r < 3; ++r)
                probeOutput[3 + long(r) * coordinateCount + j] = jacobianColumn[r];
        }
    }
    if (isProbe)
        return;
    if (lane < 12) {
        float r = 0;
        if (lane < 3)
            r = hasInertia ? pointScratch[SampleInertiaGradient + lane] : 0.0f;
        else {
            const int contribution = lane - 3;
            if (materialTerms & MaterialElastic)
                r = pointScratch[SampleElasticStress + contribution];
            if (hasDamping)
                r += pointScratch[SampleViscousStress + contribution];
        }
        productRows[long(lane) * productStride + coordinateCount] = r;
    }
    if (lane == 0) {
        float dampingEnergy = 0;
        dampingEnergy = pointScratch[SampleDampingEnergy];
        device float* sampleTotals = scratch + instance[InstanceSampleTotals] + 4 * point;
        sampleTotals[0] = pointScratch[SampleElasticEnergy];
        sampleTotals[1] = pointScratch[SampleInertiaEnergy];
        sampleTotals[2] = dampingEnergy;
        sampleTotals[3] = pointScratch[SampleInvalid];
    }
}

kernel void reducedEvaluateSample(device const int* modelIntegers [[buffer(0)]],
                                  device const float* modelScalars [[buffer(1)]],
                                  device const uint* instanceTable [[buffer(2)]],
                                  device const float* bodyState [[buffer(3)]],
                                  device float* scratch [[buffer(4)]],
                                  device const uint2* work [[buffer(5)]],
                                  device const float* inertiaInputs [[buffer(6)]],
                                  device float* probeResults [[buffer(7)]],
                                  constant uint& mode [[buffer(8)]],
                                  device float* evaluationOutput [[buffer(9)]],
                                  constant uint& maxContributions [[buffer(10)]],
                                  threadgroup float* threadgroupScratch [[threadgroup(0)]],
                                  device const ReducedStepStatus* stepStatus [[buffer(11)]],
                                  uint groupIndex [[threadgroup_position_in_grid]],
                                  uint threadIndex [[thread_index_in_threadgroup]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    evaluateSampleWork(modelIntegers, modelScalars, instanceTable, bodyState, scratch, work, inertiaInputs,
                       probeResults, mode, evaluationOutput, maxContributions, threadgroupScratch, groupIndex,
                       threadIndex);
}
// One position per lane, without per-point material or derivative scratch.
kernel void reducedEvaluatePositions(device const int* modelIntegers [[buffer(0)]],
                                     device const float* modelScalars [[buffer(1)]],
                                     device const uint* instanceTable [[buffer(2)]],
                                     device const float* bodyState [[buffer(3)]],
                                     device float* scratch [[buffer(4)]],
                                     device const uint2* work [[buffer(5)]],
                                     device float* probeResults [[buffer(7)]],
                                     device float* evaluationOutput [[buffer(9)]],
                                     device const ReducedStepStatus* stepStatus [[buffer(11)]],
                                     uint groupIndex [[threadgroup_position_in_grid]],
                                     uint threadIndex [[thread_index_in_threadgroup]]) {
    if (stepStatus->failure != ReducedStepHealthy)
        return;
    const uint2 workItem = work[groupIndex];
    device const uint* instance = instanceTable + workItem.x * InstanceTableWords;

    evaluatePositionWork(modelIntegers, modelScalars, instance, modelIntegers + instance[InstanceModelOffset],
                         bodyState, scratch, workItem.y, probeResults, evaluationOutput, threadIndex);
}
