// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Dual active-set projection onto admitted speed bounds in the mass metric.
// Rows provide J_a M^-1 J_b^T and apply M^-1 J^T times an impulse. Store only
// recently active faces. Larger systems revisit faces in the next pass.
struct SteelSpeedStep {
    int rows[8], count;
    float column[8], delta[8], impulse;
};

struct SteelSpeedLimitBlock {
    enum { capacity = 8 };
    int count = 0, rows[capacity];
    float reaction[capacity], inverse[capacity][capacity];

    void release(int k) {
        const int last = --count;
        const float pivot = inverse[k][k];
        for (int i = 0; i <= last; ++i) {
            if (i == k)
                continue;
            for (int j = 0; j <= last; ++j) {
                if (j != k)
                    inverse[i][j] -= inverse[i][k] * inverse[k][j] / pivot;
            }
        }
        if (k != last) {
            for (int i = 0; i < last; ++i) {
                if (i != k)
                    inverse[i][k] = inverse[k][i] = inverse[last][i];
            }
            inverse[k][k] = inverse[last][last];
            rows[k] = rows[last];
            reaction[k] = reaction[last];
        }
    }

    void project(int row, float correction, float diagonal, thread SteelSpeedStep& step) {
        if (count == capacity)
            count = 0;
        int slot[capacity];
        step.count = count;
        step.impulse = 0;
        for (int k = 0; k < count; ++k) {
            slot[k] = k;
            step.rows[k] = rows[k];
            step.delta[k] = 0;
        }
        // Each partial step releases one old face. The last step adds the new face.
        for (;;) {
            float direction[capacity];
            float pivot = diagonal;
            for (int k = 0; k < count; ++k) {
                direction[k] = 0;
                for (int j = 0; j < count; ++j)
                    direction[k] += inverse[k][j] * step.column[slot[j]];
                pivot -= step.column[slot[k]] * direction[k];
            }
            // Dependent faces cannot provide an independent search direction.
            if (!(pivot > 1e-5f * diagonal)) {
                count = 0;
                pivot = diagonal;
            }
            float impulse = correction / pivot;
            float fraction = 1;
            int leaving = -1;
            for (int k = 0; k < count; ++k) {
                const float withdrawn = direction[k] * impulse;
                if (withdrawn * reaction[k] > 0) {
                    const float available = reaction[k] / withdrawn;
                    if (available < fraction) {
                        fraction = available;
                        leaving = k;
                    }
                }
            }
            impulse *= fraction;
            for (int k = 0; k < count; ++k) {
                const float delta = -direction[k] * impulse;
                reaction[k] += delta;
                step.delta[slot[k]] += delta;
            }
            step.impulse += impulse;
            if (leaving >= 0) {
                correction *= 1 - fraction;
                release(leaving);
                slot[leaving] = slot[count];
                continue;
            }
            for (int k = 0; k < count; ++k) {
                for (int j = 0; j < count; ++j)
                    inverse[k][j] += direction[k] * direction[j] / pivot;
                inverse[k][count] = inverse[count][k] = -direction[k] / pivot;
            }
            inverse[count][count] = 1 / pivot;
            rows[count] = row;
            reaction[count++] = step.impulse;
            return;
        }
    }
};
