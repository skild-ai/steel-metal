#!/usr/bin/env python3
"""Generate the versioned explicit-witness fixtures shared with Swift."""
import json
from pathlib import Path


def body(position=(0, 0, .2), mass=1., velocity=(0, 0, 0, 0, 0, 0), gravity=False):
    return dict(position=list(position), mass=mass, inertia=[mass * .02] * 3,
                velocity=list(velocity), force=[0, 0, -9.81 * mass if gravity else 0, 0, 0, 0])


def contact(a, b, point, normal=(0, 0, 1), mu=.5, patch='ground', **kw):
    return dict(a=a, b=b, point=list(point), normal=list(normal), mu=mu,
                patch=patch, **kw)


def patch(a, b, z, label, x=0., half=.15):
    return [contact(a, b, (x + sx * half, sy * half, z), patch=label)
            for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]


def fixtures():
    cases = []
    def add(name, bodies, contacts, **kw):
        cases.append(dict(name=name, dt=.004, bodies=bodies, contacts=contacts, **kw))
    add('single-impact', [body(velocity=(2, 0, -1, 0, 0, 0))],
        [contact(0, -1, (0, 0, .2), impact=True, restitution=.5)])
    anisotropic = body(velocity=(1, .7, -.4, 0, 0, 0))
    anisotropic['inertia'] = [.005, .012, .008]
    add('off-center-anisotropic', [anisotropic], [contact(0, -1, (.18, .09, 0))])
    add('patch-rest', [body(gravity=True)], patch(0, -1, 0, 'ground'))
    add('patch-slide-spin', [body(velocity=(1, .4, -.1, 0, 0, 5))], patch(0, -1, 0, 'ground'))
    add('patch-tipping', [body(velocity=(0, 0, -.05, 3, 0, 0))], patch(0, -1, 0, 'ground'))
    add('two-patches', [body(gravity=True, velocity=(.02, 0, 0, 0, 0, .01))],
        patch(0, -1, 0, 'left', x=-.22, half=.08)
        + patch(0, -1, 0, 'right', x=.22, half=.08))
    for mass in [1, 50]:
        bodies = [body((0, 0, .2 + .4 * i), mass=mass if i == 3 else 1, gravity=True)
                  for i in range(4)]
        contacts = sum([patch(i, i - 1, i * .4, f'level-{i}') for i in range(4)], [])
        add(f'stack-{mass}', bodies, contacts)
    s = 2 ** -.5
    add('wedge', [body(gravity=True)],
        [contact(0, -1, (-.15, 0, .05), (s, 0, s), patch='left'),
         contact(0, -1, (.15, 0, .05), (-s, 0, s), patch='right')])
    grasp_bodies = [body(gravity=True), body((-.4, 0, .2), 10, (.1, 0, 0, 0, 0, 0)),
                    body((.4, 0, .2), 10, (-.1, 0, 0, 0, 0, 0))]
    grasp_contacts = []
    for jaw, sign in [(1, 1), (2, -1)]:
        for y, z in [(-.1, .1), (.1, .1), (.1, .3), (-.1, .3)]:
            grasp_contacts.append(contact(0, jaw, (-sign * .2, y, z),
                                          (sign, 0, 0), patch=f'jaw-{jaw}'))
    add('dynamic-grasp', grasp_bodies, grasp_contacts)
    # Three coincident bodies with a redundant loop of welds. This analytic
    # graph tests rank-deficient bilateral response, not robot geometry.
    joint_rows = []
    closure_pairs = [[0, 1], [1, 2], [2, 0]]
    for a, b in closure_pairs:
        for d in range(6):
            row = [0.] * 18
            row[a * 6 + d], row[b * 6 + d] = 1., -1.
            joint_rows.append(row)
    add('redundant-weld-loop', [body(gravity=True) for _ in range(3)],
        patch(0, -1, 0, 'support'), jointRows=joint_rows,
        closurePairs=closure_pairs)
    return dict(schema=1, cases=cases)


if __name__ == '__main__':
    path = Path(__file__).parent / 'Fixtures' / 'steel-hard-contact.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(fixtures(), indent=2) + '\n')
    print(path)
