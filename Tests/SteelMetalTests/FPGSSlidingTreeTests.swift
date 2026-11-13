import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class FPGSSlidingTreeTests: XCTestCase {
    func testSlidingAndSpinningLoadsMatchAnEquivalentRigidAssembly() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let yaw=Quat(angle:0.73,axis:F3(0,0,1))
        for count in [2,20] { for scale:Float in [0.01,1,10] { for spinning in [false,true] {
            var parts:[FPGSArticulation]=[]
            for i in 0..<count {
                var part=FPGSSystemTests.freeBox(half:F3(0.5,0.3,0.01)*scale,
                    mass:i==count-1 ? 50:1,friction:i==0 ? 0.3:0.9,
                    at:F3(0,0,(0.01+0.02*Float(i))*scale))
                part.joints[0].parentAnchor.rotation=yaw
                parts.append(part)
            }
            var assembly=parts[0]
            for i in 1..<count {
                assembly.bodies.append(parts[i].bodies[0])
                assembly.joints.append(FPGSJoint(type:.fixed,parent:0,child:Int32(i),
                    parentAnchor:Transform(position:F3(0,0,0.02*Float(i)*scale),rotation:Quat(real:1,imag:.zero))))
            }
            var reference=FPGSModel(articulations:[assembly],worlds:1,gravity:F3(0,0,-9.81*scale))
            for a in 0..<count {for b in a+1..<count {reference.collisionExcluded.insert(UInt64(a)<<32 | UInt64(b))}}
            let model=FPGSModel(articulations:parts,worlds:1,gravity:reference.gravity)
            var options=FPGSOptions();options.angularDamping=0
            // This audit exercises the hard-contact tree solve explicitly.
            options.contactRegularization=0
            options.iterations=12;options.velocityIterations=1;options.contactMargin=0.0001*scale
            for mode in FPGSGPUSolveMode.allCases {
                let gpu=try FPGSMetalSolver(model:model,options:options,
                    capacity:FPGSCapacity(maxRowsPerWorld:count*32),solveMode:mode)
                let rigid=try FPGSMetalSolver(model:reference,options:options,
                    capacity:FPGSCapacity(maxRowsPerWorld:count*32),solveMode:mode)
                var actual=FPGSState(model:model),expected=FPGSState(model:reference)
                for i in 0..<count {
                    actual.qd[i*6]=scale;actual.qd[i*6+1]=0.3*scale
                    actual.qd[i*6+5]=spinning ? 3:0
                }
                expected.qd=Array(actual.qd.prefix(6))
                gpu.upload(actual);rigid.upload(expected)
                try gpu.run(steps:1,dt:1/240);try rigid.run(steps:1,dt:1/240)
                gpu.download(into:&actual);rigid.download(into:&expected)
                let rows=Int(gpu.bRowCount.contents().assumingMemoryBound(to:Int32.self)[0])
                let selected=gpu.bTreeRows.contents().assumingMemoryBound(to:UInt32.self)
                XCTAssertTrue((0..<rows).contains{selected[$0] != 0},"tree candidate must be exercised: count=\(count) scale=\(scale) spin=\(spinning) \(mode)")
                for i in 0..<count {for d in 0..<6 {
                    XCTAssertEqual(actual.qd[i*6+d],expected.qd[d],accuracy:d<3 ? 0.001*scale:0.001,
                        "count=\(count) scale=\(scale) spin=\(spinning) \(mode) body=\(i) dof=\(d)")
                }}
            }
        } } }
    }
}
