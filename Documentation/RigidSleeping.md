# Opt-in sleeping for interactive rigid scenes

> Note for steel-metal: the API below (`RigidSleepSettings`, `configureRigidSleeping`,
> `wakeRigidBodies`, `rigidIslandStatistics`) belongs to the AVBD `GPUSolver` in `avbd-metal`
> and is not part of this repository. The FPGS solver's own articulation sleeping lives in
> `Sources/SteelMetal/FPGSSleep.swift` (for example `wake(bodies:holdSteps:)`).

```swift
var sleep = RigidSleepSettings()
sleep.quietTime = 0.8
sleep.energyThreshold = 0.00005 // optional kinetic energy per unit mass, m²/s²
try solver.configureRigidSleeping(sleep, groups: [[sofaBody, pillowBody]])
// Interaction APIs wake affected bodies/islands automatically.
solver.wakeRigidBodies() // explicit global wake
try solver.configureRigidSleeping(nil) // disable and restore original inverse masses
```

Sleeping is disabled by default. The host tracks quiet rigid contact/joint
islands. Optional groups bind bodies into a shared wake/sleep unit; they do not
weld their geometry or joints, and groups are never inferred from asset names.
Sleeping geometry remains available for collisions and picking. Nearby moving
bodies and modified supports wake sleepers; pose edits, settings changes,
motors and drag/impulse operations also wake the appropriate state. Picking is
read-only; conservative global edits wake all bodies.

A nil `energyThreshold` uses the linear/angular velocity thresholds. Energy mode
accounts for body inertia and pose drift as well as velocity. `bodyMass` reports
physical mass while asleep, and `rigidIslandStatistics` exposes component and
rebuild counts.

## Islands

Connectivity is cached while contact/joint edges are unchanged. New contacts
merge components; removed contacts and broken joints allow rebuilding and
splitting. Static supports do not merge otherwise independent dynamic islands.
Sleeping components keep their connectivity until woken, since sleep-sleep
pairs need not be emitted. Swept world AABBs, angular inflation, and collision
domains limit unnecessary wakeups.

## Scope

This path synchronizes at a retirement boundary each step. It is intended for
mostly settled interactive rigid scenes, not fully pipelined training, and is
not a GPU-native island scheduler. Deformables are rejected when enabling it.
Do not infer reduced render cost from sleeping counts.
