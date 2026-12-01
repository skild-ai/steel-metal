// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import MetalSimRenderer

/// The texture images of a scene, loaded once as the renderer's material library: material `i + 1`
/// shows `images[i]` (sRGB, mipmapped, repeating) times the mesh's color, with the roughness 0.45
/// and no metalness of every other body surface, as the WebGPU viewer's `bodyMaterial`. The
/// renderer takes its library when it is made, so every scene it draws uses these images.
@MainActor
public final class SceneTextures {
    public let device: MTLDevice
    public let images: [URL]
    public let library: GPUSimMaterialLibrary

    public init(device: MTLDevice, images: [URL]) throws {
        self.device = device
        self.images = images
        let materials = try images.map { image -> GPUSimSurfaceMaterial in
            var material = GPUSimSurfaceMaterial()
            material.roughness = 0.45
            do {
                material.baseColorTexture = try GPUSimMaterialLibrary.loadTexture(
                    device: device, url: image, sRGB: true)
            } catch {
                throw ViewerError.rendering("cannot load the texture \(image.path): \(error)")
            }
            return material
        }
        do {
            library = try GPUSimMaterialLibrary(device: device, materials: materials)
        } catch {
            throw ViewerError.rendering("cannot make the material library of \(images.count) textures: \(error)")
        }
    }

    /// The material showing `image`.
    public func materialID(of image: URL) throws -> UInt32 {
        guard let index = images.firstIndex(of: image) else {
            throw ViewerError.rendering(
                "the texture \(image.lastPathComponent) is not among the renderer's \(images.count) images")
        }
        return UInt32(index + 1)
    }
}
