import SteelMetal

public enum DemoSetup {
    /// The capacity to retry with after a step demanded `demanded` rows: at least that, and at
    /// least half again the current one.
    public static func grown(_ capacity: SteelCapacity, demanded: Int) -> SteelCapacity {
        let current = capacity.maxRowsPerWorld
        let rows = max(demanded, current + current / 2)
        // Keep the default coupled budget, but preserve independently sized contact storage.
        let pairs = capacity.maxContactPairsPerWorld == current ? rows : capacity.maxContactPairsPerWorld
        return SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: pairs)
    }
}
