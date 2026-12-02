# cppgrm

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)

`cppgrm` is a lightweight, **header-only** C++ implementation of the Global Relational Model engine. It solves sparse or dense systems of mathematical relations over node networks using weighted least squares, Householder QR factorization, Gauss-Newton iterations, and Levenberg-Marquardt damping.

On top of the solver, an optional layer (`grm_belief.hpp`) gives each node a **belief**: a law of its value in time, learned from what the network finds, plus a small learned **view** of the nodes around it. With it, a network can predict, remember, and skip work when nothing surprising happens. Another (`discover_groups.hpp`) finds where, and for which rows, a relation is missing something.

## cppgrm and pygrm

`cppgrm` started as a port of `grm.py` (pygrm), and its core still is one: the two give the same numbers. It is now also taking its own directions: some extensions exist only in C++.

| Header                | Status                                                            |
| --------------------- | ----------------------------------------------------------------- |
| `grm.hpp`             | **Same numbers as pygrm.** The solver, step by step, as `grm.py`. |
| `discover.hpp`        | **Same numbers as pygrm** (`pygrm.discover.hidden_node`).         |
| `grm_belief.hpp`      | **C++ only.** Beliefs, views and minds.                           |
| `discover_groups.hpp` | **C++ only.** Hidden nodes group by group.                        |

The C++-only headers never change the shared ones: they only include them. A program that uses only `grm.hpp` and `discover.hpp` gives what pygrm gives.

## Features

- **Header-only:** No complicated compilation steps or pre-compiled binaries required; just drop the headers into your project or fetch them via CMake.
- **Multiple Relation Types:**
  - **Log-linear relations:** Ideal for products, ratios, and power-laws (`sum(coeff * log10(node)) = rhs`).
  - **Sum relations:** Linear combinations of node values with arbitrary exponents (`sum(coeff * value^p) = K`).
  - **Arbitrary Functions (`fn`):** Custom equations with optional analytic gradients or automatic finite-difference fallback.
- **Robust Solver:** Combines warm-starts on linear subsets, exact steps for log-linear networks, damped Gauss-Newton, continuation methods for tight nonlinear constraints, and covariance/uncertainty estimation.
- **Beliefs (optional, `grm_belief.hpp`):** Each node can learn a law of its value in time (level, trend, periodic modes) and a sketch of the network around it.
  - **Predict:** Read a node's value before it is measured (`recall(name, t)` in the future).
  - **Remember:** Rewind any node to any past time from its law alone; the law simplifies as it ages (modes the data no longer supports are dropped).
  - **Skip:** When every measurement falls where the beliefs expected it, the views answer and the full solve is skipped; a surprise brings the solver back.
  - **Non-intrusive:** `grm.hpp` is untouched. Beliefs enter a solve as extra measurements, and they learn only what the network added to them, never their own prediction.
  - **Deterministic:** No randomness anywhere; the same inputs give the same beliefs, to the bit.
- **Discovery (optional, `discover.hpp`):** Tells whether a relation's residuals show a node nobody mentioned (same numbers as `pygrm.discover.hidden_node`). It refuses to invent one when nothing is missing, and does not judge on too few rows.
- **Discovery by groups (optional, `discover_groups.hpp`, C++ only):** A node is often missing only somewhere. The rows are split by a key you give (a colour, a place, a player, a day…) and each group is judged on its own, with the same rules; `exact` tells the groups where every row carried the same residual (the verdict to trust on noiseless data).

## Requirements

- A compiler supporting **C++17** (GCC, Clang, MSVC).
- No external dependencies (relies purely on the C++ Standard Library).

## Installation via CMake (FetchContent)

You can easily integrate `cppgrm` into your project using CMake's `FetchContent`:

```cmake
include(FetchContent)
FetchContent_Declare(cppgrm
    GIT_REPOSITORY https://github.com/innermost47/cppgrm.git
    GIT_TAG        main # Or use a specific tag like v1.0.0
    GIT_SHALLOW    ON
)
FetchContent_MakeAvailable(cppgrm)

# Link it to your target
target_link_libraries(your_target PRIVATE grm::cppgrm)
```

## Quick Example

```cpp
#include <iostream>
#include "grm.hpp"

int main() {
    grm::Network net;

    // Add nodes with initial guesses
    int a = net.add_node("a", 2.0);
    int b = net.add_node("b", 3.0);

    // Add a log-linear relation: log10(a) + log10(b) = log10(6)  ->  a * b = 6
    net.add_log("mult", {{"a", 1.0}, {"b", 1.0}}, std::log10(6.0));

    // Solve the network
    grm::Result res = net.solve();

    std::cout << "a = " << res["a"] << "\n";
    std::cout << "b = " << res["b"] << "\n";

    return 0;
}
```

## Beliefs: nodes that learn their own law in time

`grm_belief.hpp` wraps an existing `grm::Network` in a `grm::Mind`. You keep building and solving your network as before; the mind adds three things per attached node:

| Piece    | What it is                                                                                                                                                                                                                      |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Belief` | The node's law in time: a level, a slow trend and periodic modes (cosine/sine pairs over chosen periods), fitted by recursive least squares with forgetting. It gives a value and a doubt at any time: past, present or future. |
| `View`   | The node's sketch of the others: its value as a weighted sum of theirs (in solver space), keeping only the few that matter.                                                                                                     |
| `Mind`   | Runs the network moment by moment: injects beliefs as measurements, solves (or skips when nothing is surprising), then lets every belief and view learn.                                                                        |

Values live in the solver's space: `log10(value)` for positive nodes, the value itself for signed (`lin`) nodes. The mind must be told which nodes are `lin` when they are attached.

### Example: learning a rhythm

A network of three nodes: `force` and `palm` (signed) are measured on every beat; `loudness` (positive) is never measured, the relation gives it.

```cpp
#include <cmath>
#include <iostream>
#include "grm_belief.hpp"

int main() {
    grm::Network net;
    net.add_node("force", 0.0, /*lin=*/true);
    net.add_node("palm", 0.0, /*lin=*/true);
    net.add_node("loudness", 1.0);
    const int f = net.index("force"), p = net.index("palm"), l = net.index("loudness");
    // loudness = 0.8 * exp(force) * (1 - 0.6 * palm), written as f(values) = 0
    net.add_fn("loudness law", {"force", "palm", "loudness"},
        [f, p, l](const grm::Values &v) {
            return std::log10(v[l]) - std::log10(0.8 * std::exp(v[f]) * (1.0 - 0.6 * v[p]));
        }, 1e-6);

    grm::MindSettings settings;
    settings.belief.periods = {2, 3, 4, 8, 16}; // periods the laws may use, in your time unit (here: beats)

    grm::Mind mind(net, settings);
    mind.attach("force", /*lin=*/true);
    mind.attach("palm", /*lin=*/true);
    mind.attach("loudness");

    const double force[4] = {0.875, -0.25, 0.0, -0.25};
    const double palm[4]  = {0.0, 0.5, 0.0, 0.0};

    for (int t = 0; t < 128; ++t) {
        grm::Step step = mind.step(t, {{"force", {force[t % 4], 0.02}},
                                       {"palm",  {palm[t % 4], 0.02}}});
        // step.result is a grm::Result, as from Network::solve
        // step.solved tells whether the network was solved (true) or the views answered (false)
    }

    std::cout << "next beat's loudness, before it is played: " << mind.recall("loudness", 128) << "\n";
    std::cout << "force at beat 0, from memory: " << mind.recall("force", 0) << "\n";
    std::cout << "numbers in force's law: " << mind.belief("force").size() << "\n";
    std::cout << "solves: " << mind.solves() << ", skipped: " << mind.skipped() << "\n";
}
```

On this pattern the laws find the rhythm, keep only the modes they need (3 numbers for `force`), predict the next bar exactly, and after about ten bars answer every beat without solving. A beat played differently is a surprise: that node's belief steps aside, the network is solved, and the law reopens to relearn.

### API

```cpp
// a node gets a belief (lin: a signed node of the network)
void Mind::attach(const std::string &name, bool lin = false);

// one moment: solve (or skip when nothing is surprising), then learn
grm::Step Mind::step(double t, const std::map<std::string, grm::Measurement> &measured);

// a node's law read at any time, as a value (rewind or run ahead)
double Mind::recall(const std::string &name, double t) const;

// the measurements with the beliefs added (to call Network::solve yourself)
std::map<std::string, grm::Measurement> Mind::with_beliefs(double t, const std::map<std::string, grm::Measurement> &measured) const;

// the measured nodes far from what their belief expected
std::vector<std::string> Mind::surprising(double t, const std::map<std::string, grm::Measurement> &measured) const;

// the views' answer, without a solve
grm::Result Mind::imagine(double t, const std::map<std::string, grm::Measurement> &measured) const;

const grm::Belief &Mind::belief(const std::string &name) const; // .at(t), .doubt(t), .size(), .knows(), .calm()
std::vector<std::string> Mind::attends(const std::string &name) const; // the nodes its view still uses
int Mind::solves() const;
int Mind::skipped() const;
```

### Settings

| Setting              | Default | Meaning                                                                                                             |
| -------------------- | ------- | ------------------------------------------------------------------------------------------------------------------- |
| `belief.periods`     | (empty) | Periods the laws may use, in the caller's time unit. Empty: level and trend only.                                   |
| `belief.forgetting`  | `0.98`  | Per observation: how fast the old weighs less.                                                                      |
| `belief.horizon`     | `64`    | Time scale of the trend; the doubt also grows with distance from the last observation over this scale.              |
| `belief.keep`        | `3`     | A part of the law stays while its coefficient is above `keep` times its own doubt.                                  |
| `belief.surprise`    | `4`     | Beyond this many sigmas, a belief reopens its whole law.                                                            |
| `belief.prior`       | `100`   | Variance of a coefficient before any data.                                                                          |
| `belief.settle`      | `3`     | Observations per number of the law before it may simplify (and after a surprise, before it is trusted alone again). |
| `view_forgetting`    | `0.99`  | Forgetting of the views.                                                                                            |
| `view_keep`          | `3`     | A view keeps a neighbour while its weight is above `view_keep` times its doubt.                                     |
| `surprise`           | `3`     | A measurement this many sigmas from its belief is a surprise (the solver runs).                                     |
| `widen`              | `10`    | When surprised, every other belief is held this many times more loosely.                                            |
| `trust_after`        | `16`    | Full solves before the views may answer alone.                                                                      |
| `skip_when_expected` | `true`  | Set to `false` to always solve (beliefs are still injected and learned).                                            |

### Good to know

- **Nothing changes until you attach a node.** A `Mind` with no node attached gives exactly what `Network::solve` gives, to the bit.
- **Skipping needs every node attached.** The views only answer alone when they cover the whole network.
- **In the fast path, only measurements are learned.** Beliefs never learn from the mind's own imagination.
- **After a surprise, the law needs time.** It reopens and is trusted alone again after `settle` × (number of features) observations. Lower `settle` for faster recovery, at the cost of a less sure law.

### Tests

From the project's root:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -I. -o test_belief tests/test_belief.cpp
./test_belief
```

On Windows with MinGW, add `-static` if the program prints nothing: without it, the executable may not find MinGW's C++ runtime DLLs and stops silently.

`tests/test_belief.cpp` checks: identity with the plain solver when nothing is attached, prediction of the next bar, rewinding, simplification of the laws, skipping on a known pattern, a surprise handled by the solver, relearning after a lasting change, and determinism.

## Discovery: finding a node nobody mentioned

`discover.hpp` is independent of the solver (it does not even include `grm.hpp`). It reads the residuals of one relation, row after row, and says whether they point to something missing.

A residual is how far the relation is from holding on one row, **divided by the relation's sigma**. If the residuals keep the same sign far beyond what chance gives, a node is missing from the relation:

- `t = |mean| / (sd / sqrt(n))` must be above `threshold` (3 by default),
- and `|mean|` must be above 1 sigma,
- and there must be at least `min_rows` rows (10 by default); below that, it does not judge.

```cpp
namespace grm::discover {
    struct HiddenNode {
        bool needed;        // is a node missing?
        double value;       // the mean residual: what the missing node would carry, in sigmas
        double sigma;       // its uncertainty (standard error of the mean), in sigmas
        double t;           // how many of those it stands from zero
        std::size_t rows;   // rows judged
    };
    HiddenNode hidden_node(const std::vector<double> &residuals, double threshold = 3.0, std::size_t min_rows = 10);
}
```

### Example: a factor nobody wrote down

The model says `power = voltage * current` (in log space, sigma 0.01 dex). The data were made with a factor of 2 that nobody wrote down.

```cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "discover.hpp"

int main() {
    const double sigma = 0.01; // the relation's sigma, in dex
    std::vector<double> residuals;
    for (int row = 0; row < 20; ++row) {
        const double U = 1.0 + row, I = 0.5 + 0.1 * row;
        const double P = 2.0 * U * I * (1.0 + 0.005 * std::sin(row)); // the hidden factor, plus a small wobble
        const double r = std::log10(P) - std::log10(U) - std::log10(I); // how far the relation is from holding
        residuals.push_back(r / sigma);                                  // in its sigmas
    }
    grm::discover::HiddenNode h = grm::discover::hidden_node(residuals);
    std::cout << "missing node: " << (h.needed ? "yes" : "no") << "\n";              // yes
    std::cout << "it carries " << h.value << " sigmas, t = " << h.t << "\n";         // 30.1 sigmas, t = 878
    std::cout << "as a factor: " << std::pow(10.0, h.value * sigma) << "\n";         // 2.00003
}
```

Without the factor (only the wobble), `needed` is `false`: nothing is invented.

### Using it with a network

`grm::Result` gives node values, not per-relation residuals, so the residuals are computed by the caller: evaluate the relation on each solved (or measured) row, divide by its sigma, and pass the list to `hidden_node`. When a node is needed, add it to the network (for a log-linear relation: a new positive node with coefficient 1 in that relation, guessed at `10^(value * sigma)`) and solve again.

## Discovery by groups: where something is missing

`discover_groups.hpp` (C++ only) includes `discover.hpp` and changes nothing in it.

```cpp
namespace grm::discover {
    // one verdict per key (keys: any ordered type), each group judged by hidden_node
    template <class Key>
    std::map<Key, HiddenNode> hidden_nodes_by(const std::vector<double> &residuals, const std::vector<Key> &keys,
                                              double threshold = 3.0, std::size_t min_rows = 10);

    // needed, and every row of the group carried the same residual
    bool exact(const HiddenNode &verdict);
}
```

With a single key for every row, `hidden_nodes_by` gives exactly what `hidden_node` gives. Groups are visited in the keys' order: the same rows give the same verdicts.

### Example: a factor missing for one device only

The same relation, `power = voltage * current`, measured on three devices. Only device B has a factor nobody wrote down. Judged all at once, the rows say that something is missing, but not where; judged group by group, they say which device, and what it carries.

```cpp
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "discover_groups.hpp"

int main() {
    const double sigma = 0.01; // the relation's sigma, in dex
    const std::string devices[3] = {"A", "B", "C"};
    std::vector<double> residuals;
    std::vector<std::string> keys;
    for (int row = 0; row < 60; ++row) {
        const std::string device = devices[row % 3];
        const double U = 1.0 + row, I = 0.5 + 0.1 * row;
        const double factor = device == "B" ? 2.0 : 1.0;                   // the factor nobody wrote down
        const double P = factor * U * I * (1.0 + 0.005 * std::sin(row));   // plus a small wobble
        residuals.push_back((std::log10(P) - std::log10(U) - std::log10(I)) / sigma);
        keys.push_back(device);
    }

    // all rows at once: needed = 1, 10.04 sigmas (something is missing, but not where)
    grm::discover::HiddenNode all = grm::discover::hidden_node(residuals);
    std::cout << "all rows: needed = " << all.needed << ", " << all.value << " sigmas\n";

    // group by group: A: needed = 0 / B: needed = 1, factor 2.00045 / C: needed = 0
    for (auto &[device, h] : grm::discover::hidden_nodes_by(residuals, keys))
        std::cout << device << ": needed = " << h.needed << ", factor " << std::pow(10.0, h.value * sigma) << "\n";
}
```

Note the mean over all rows (10 sigmas, a factor of about 1.26): it is a blend of the three devices and true for none of them. Grouping finds the node where it belongs.

## License

This project is licensed under the terms of the **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)**. See the [LICENSE](LICENSE) file for details.

Copyright (C) 2026 Anthony Charretier