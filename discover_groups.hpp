// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Anthony Charretier
//
// What a network can find by itself in what it has seen, group by group (depends only on discover.hpp, which it
// does not change).
//
// hidden_node judges all the rows of a relation at once: one node missing everywhere. Often a node is missing only
// somewhere: for the rows that share something (a colour next to them, a place, an object). hidden_nodes_by splits
// the rows by a key the caller gives (any ordered value: a number, a string, a tuple), and judges each group with
// hidden_node, with the same rules: a residual that keeps the same sign far beyond chance, beyond 1 sigma, on enough
// rows. Groups are visited in the keys' order, so the same rows give the same verdicts.
//
// exact says whether a verdict is not only needed but exact: every row of the group carried the same residual (no
// spread at all). For data with no noise (grids, counts, symbols) that is the verdict to trust.
#pragma once

#include "discover.hpp"

#include <cstddef>
#include <map>
#include <stdexcept>
#include <vector>

namespace grm
{
    namespace discover
    {
        // one verdict per key: is a node missing for the rows of that key, and what it carries (in sigmas)
        template <class Key>
        std::map<Key, HiddenNode> hidden_nodes_by(const std::vector<double> &residuals, const std::vector<Key> &keys,
                                                  double threshold = 3.0, std::size_t min_rows = 10)
        {
            if (residuals.size() != keys.size())
                throw std::invalid_argument("hidden_nodes_by: one key per residual");
            std::map<Key, std::vector<double>> groups;
            for (std::size_t i = 0; i < residuals.size(); ++i)
                groups[keys[i]].push_back(residuals[i]);
            std::map<Key, HiddenNode> verdicts;
            for (auto &[key, rows] : groups)
                verdicts[key] = hidden_node(rows, threshold, min_rows);
            return verdicts;
        }

        // needed, and every row carried the same residual
        inline bool exact(const HiddenNode &verdict) { return verdict.needed && verdict.sigma == 0.0; }

    } // namespace discover
} // namespace grm