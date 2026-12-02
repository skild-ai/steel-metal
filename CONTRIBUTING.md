# Contributing

steel-metal is the Metal implementation of Steel. Changes to Steel's reference behavior go to
[Newton](https://github.com/newton-physics/newton), where `SolverSteel` lives; changes to the Metal
implementation, its APIs and its documentation go here.

## Setup

You need a Mac with Apple silicon, macOS 14 or later, and Xcode 16 or later or its Command Line
Tools (Swift 6 and the macOS 15 SDK). For the Python package, Python 3.10 or later;
[python/README.md](python/README.md) sets up a virtual environment with NumPy, MLX and pytest.

```bash
git clone https://github.com/skild-ai/steel-metal.git
cd steel-metal
swift build -c release
```

## Checks

The checks need a Mac with Metal and there is no CI that has one, so run them before opening a pull
request and paste what you ran, with the results, into its description.

```bash
swift test -c release --filter SolverTests           # solver regression suite
swift test -c release                                # every Swift test target
swift build -c release --product SteelC && (cd python && python -m pytest -q)
Tools/format.sh --check                              # formatting
```

- Run GPU tests and timings under `Tools/gpu_lock.sh <command>` so that two runs do not share the
  GPU.
- A change to solver behavior needs a test that shows it, and, where Newton defines the behavior, a
  comparison against a Newton export. [Documentation/NewtonFeatureParity.md](Documentation/NewtonFeatureParity.md)
  describes the comparisons and their limits.
- A performance claim needs the scene, the chip, the build and the protocol from
  [Documentation/Performance.md](Documentation/Performance.md): release builds, interleaved rounds,
  the first round discarded.

## Pull requests

Branch from `main` and open a pull request into `main`. Keep one change per pull request. Say what
changed, why, and which checks you ran on which Mac.

## Third-party code and assets

- Keep existing copyright and SPDX headers. A file ported from Newton keeps Newton's header.
- Code or data ported from another project names its source in the file and gets an entry, with the
  full license text, in [Documentation/THIRD_PARTY_NOTICES.md](Documentation/THIRD_PARTY_NOTICES.md). Add only material whose
  license allows redistribution.
- Prefer small hand-written or generated test fixtures over third-party robot models and meshes.

## Contribution terms

Contributions are accepted under the [Apache License, Version 2.0](LICENSE), the license of the
project: what you submit is licensed inbound under the same terms it is distributed outbound, as
Apache-2.0 section 5 sets out. There is no CLA and no sign-off. You keep the copyright in your
contribution. A new file you write starts with this header (in the comment style of its language):

```swift
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
```

The project's authors are listed in [Documentation/AUTHORS](Documentation/AUTHORS).

## What is public

Everything in this repository, including issues and pull requests, is public. Link only to public
repositories, commits and pages, and leave out absolute paths from your machine and private notes.
