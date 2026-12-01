// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Anthony Charretier
//
// grm::discover::hidden_node against pygrm.discover.hidden_node: the same residuals, the same verdicts and numbers
// (golden values printed by pygrm, 01/12/2026).
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "../discover.hpp"

namespace
{
int failures = 0;

void expect(bool ok, const std::string& what)
{
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

bool same(double a, double b)
{
    if (std::isinf(a) || std::isinf(b))
        return a == b;
    return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b));
}

struct Golden
{
    const char* name;
    std::vector<double> residuals;
    bool needed;
    double value, sigma, t;
};
} // namespace

int main()
{
    const double inf = std::numeric_limits<double>::infinity();
    const Golden cases[] = {
        {"shifted", {2.1, 1.7, 2.5, 1.9, 2.2, 2.4, 1.8, 2.0, 2.3, 2.6, 1.9, 2.1}, true, 2.125, 0.08176555546564863,
         25.98893859276423},
        {"noise", {0.3, -0.5, 0.8, -0.2, 0.1, -0.9, 0.4, 0.6, -0.3, -0.1, 0.2}, false, 0.03636363636363637,
         0.1503164705623241, 0.2419138516730893},
        {"small_mean", {0.5, 0.6, 0.4, 0.55, 0.45, 0.5, 0.52, 0.48, 0.51, 0.49}, false, 0.5, 0.016996731711975948,
         29.417420270727607},
        {"too_few", {3.0, 3.1, 2.9, 3.2, 2.8, 3.0}, false, 0.0, inf, 0.0},
        {"constant", std::vector<double>(10, 1.5), true, 1.5, 0.0, inf},
        {"zero", std::vector<double>(10, 0.0), false, 0.0, 0.0, 0.0},
    };
    for (const Golden& g : cases)
    {
        const auto v = grm::discover::hidden_node(g.residuals);
        expect(v.needed == g.needed && same(v.value, g.value) && same(v.sigma, g.sigma) && same(v.t, g.t) &&
                   v.rows == g.residuals.size(),
               std::string("hidden_node, ") + g.name + ": as pygrm");
    }
    std::printf("%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
