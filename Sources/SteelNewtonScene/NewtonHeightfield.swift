import SteelScene
import SteelSceneIO

extension SteelScene {
    func heightfield(at index: Int) throws -> SceneHeightfield {
        let field = "shapes[\(index)].heightfield"
        guard let h = shapes[index].heightfield else { throw SceneDescriptionError(field, "missing sample data") }
        let heights = try binary.floats(h.heights, field: field + ".heights")
        return try SceneHeightfield(rows: h.rows, columns: h.columns, halfExtents: SIMD2(h.hx, h.hy), heights: heights)
    }
}
