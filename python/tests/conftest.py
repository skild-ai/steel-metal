# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

import steel_metal as sm

WORLDS = 8
LINKS = 3


@pytest.fixture(scope="session")
def chain_sim():
    """One shared 8-world, 3-link pendulum sim (creation compiles shaders).
    Tests restore it with set_state(zeros) and zero controls."""
    sim = sm.Sim(sm.pendulum_chain(LINKS), worlds=WORLDS, dt=1.0 / 240.0, substeps=2)
    yield sim
    sim.close()


@pytest.fixture
def sim(chain_sim):
    for name in chain_sim.INPUTS:
        getattr(chain_sim, name).numpy()[:] = 0.0
    chain_sim.set_state(np.zeros((WORLDS, LINKS), np.float32))
    return chain_sim
