# Contact materials

Each shape supplies friction and restitution. The solver combines the two materials using the configured rule (`average`, `min`, `multiply` or `max`). Restitution sets the target rebound speed for impacts above the velocity threshold.

The default friction law is `patch`, which applies fixed-normal Coulomb friction with persistent friction patches ($\beta = 0.2$) to resist drift. `point` applies fixed-normal Coulomb friction per contact point without persistent patches. Impulse warm starting is a separate switch. The coupled point laws are `bisection`, `bisection_desaxce` and `coulomb_newton`, which require zero regularization and no rolling friction. [Contact material options](../Sources/Scene/Config/SteelContactMaterial.swift) · [Solver validation](../Sources/Scene/Config/SteelSolverConfiguration.swift)

Spin friction resists rotation about a contact normal. Rolling friction resists rotation in the tangent plane. Both depend on contact load. Articulated patch torsion also depends on an authored patch radius. Two movable links in the same articulation cannot currently use that torsion path. Adhesive contacts can carry tensile load on the supported Metal paths. [Newton feature parity](NewtonFeatureParity.md)

Request `observables="contact_f"` when constructing a Python simulation to read contact forces. Indexed force readback is useful when a caller needs to retain input contact order, including zero entries for inactive witnesses. [Python API](PythonAPI.md)
