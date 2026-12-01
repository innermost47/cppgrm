// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Anthony Charretier
//
// What a network can find by itself in what it has seen: a node nobody mentioned (pygrm.discover.hidden_node, the
// same numbers).
//
// hidden_node says whether the residuals of a relation (how far it was from holding, row after row, in its sigmas)
// show something missing: a residual that keeps the same sign, far beyond what chance gives (|mean| / (sd / sqrt(n))
// above the threshold, 3 by default, and the mean beyond 1 sigma). It refuses to invent one when nothing is missing,
// and on too few rows (10 by default) it does not judge.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace grm
{
namespace discover
{
// the verdict on a relation's residuals: whether a node is missing, the mean residual (what the node would carry, in
// sigmas), its uncertainty, how many of those it stands from zero, and the rows judged
struct HiddenNode
{
    bool needed = false;
    double value = 0.0;
    double sigma = std::numeric_limits<double>::infinity();
    double t = 0.0;
    std::size_t rows = 0;
};

inline HiddenNode hidden_node(const std::vector<double>& residuals, double threshold = 3.0, std::size_t min_rows = 10)
{
    HiddenNode verdict;
    const std::size_t n = residuals.size();
    verdict.rows = n;
    if (n < min_rows)
        return verdict;
    double sum = 0.0;
    for (double r : residuals)
        sum += r;
    const double mean = sum / (double)n;
    double squares = 0.0;
    for (double r : residuals)
        squares += (r - mean) * (r - mean);
    const double sd = std::sqrt(squares / (double)(n > 1 ? n - 1 : 1));
    const double s = sd > 0.0 ? sd / std::sqrt((double)n) : 0.0;
    double t = 0.0;
    if (s > 0.0)
        t = std::fabs(mean) / s;
    else if (mean != 0.0)
        t = std::numeric_limits<double>::infinity();
    verdict.value = mean;
    verdict.sigma = s;
    verdict.t = t;
    verdict.needed = t > threshold && std::fabs(mean) > 1.0;
    return verdict;
}
} // namespace discover
} // namespace grm
