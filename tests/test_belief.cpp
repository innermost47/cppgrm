// SPDX-License-Identifier: AGPL-3.0-or-later
// Tests of grm_belief.hpp on the guitar roll's pattern:
//   feel_force 4 0.875 -0.25 0 -0.25
//   feel_palm  4 0     0.5   0  0
// Three nodes: force and palm (signed), loudness (positive), tied by
//   loudness = 0.8 * exp(force) * (1 - 0.6 * palm)
// Each beat, force and palm are measured; loudness never is: the network finds it.
#include "grm_belief.hpp"

#include <cstdio>

using namespace grm;

static int failures = 0;
static void check(bool ok, const char *what)
{
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok)
        ++failures;
}

static const double Force[4] = {0.875, -0.25, 0.0, -0.25};
static const double Palm[4] = {0.0, 0.5, 0.0, 0.0};
static const double Sigma = 0.02; // how precisely a beat's feel is measured

static double loudness_of(double force, double palm) { return 0.8 * std::exp(force) * (1.0 - 0.6 * palm); }

static void build(Network &net)
{
    net.add_node("force", 0.0, true);
    net.add_node("palm", 0.0, true);
    net.add_node("loudness", 1.0);
    const int f = net.index("force"), p = net.index("palm"), l = net.index("loudness");
    net.add_fn("loudness law", {"force", "palm", "loudness"},
               [f, p, l](const Values &v) { return std::log10(v[l]) - std::log10(loudness_of(v[f], v[p])); }, 1e-6);
}

static std::map<std::string, Measurement> beat(int t, double force_shift = 0.0)
{
    return {{"force", {Force[t % 4] + force_shift, Sigma}}, {"palm", {Palm[t % 4], Sigma}}};
}

static MindSettings settings()
{
    MindSettings s;
    s.belief.periods = {2, 3, 4, 8, 16};
    return s;
}

int main()
{
    std::printf("1. no belief attached: the mind gives exactly what the network gives\n");
    {
        Network a, b;
        build(a);
        build(b);
        Mind mind(b, settings());
        bool same = true;
        for (int t = 0; t < 12; ++t)
        {
            const Result plain = a.solve(beat(t));
            const Step step = mind.step(t, beat(t));
            for (size_t i = 0; i < plain.values.size(); ++i)
                same = same && plain.values[i] == step.result.values[i] && plain.sigma_dex[i] == step.result.sigma_dex[i];
        }
        check(same, "bit-identical values and doubts over 12 beats");
    }

    Network net;
    build(net);
    Mind mind(net, settings());
    mind.attach("force", true);
    mind.attach("palm", true);
    mind.attach("loudness");

    std::printf("2. after 16 bars, the next bar is known before it is played\n");
    for (int t = 0; t < 64; ++t)
        mind.step(t, beat(t));
    double worst = 0.0, worst_loud = 0.0;
    for (int t = 64; t < 68; ++t)
    {
        const double f = mind.recall("force", t), p = mind.recall("palm", t), l = mind.recall("loudness", t);
        const double lt = loudness_of(Force[t % 4], Palm[t % 4]);
        std::printf("     beat %d: force %+.3f (played %+.3f)  palm %.3f (%.3f)  loudness %.3f (%.3f)\n", t, f, Force[t % 4], p,
                    Palm[t % 4], l, lt);
        worst = std::max({worst, std::abs(f - Force[t % 4]), std::abs(p - Palm[t % 4])});
        worst_loud = std::max(worst_loud, std::abs(std::log10(l / lt)));
    }
    check(worst < 0.03, "force and palm predicted within 0.03");
    check(worst_loud < 0.02, "loudness (never measured) predicted within 0.02 dex");

    std::printf("3. rewinding: beat 0, read from the laws only\n");
    std::printf("     force %+.3f  palm %.3f  (played %+.3f, %.3f)\n", mind.recall("force", 0), mind.recall("palm", 0), Force[0], Palm[0]);
    check(std::abs(mind.recall("force", 0) - Force[0]) < 0.05, "force at beat 0 remembered");
    const int sizes = mind.belief("force").size() + mind.belief("palm").size() + mind.belief("loudness").size();
    std::printf("     numbers held by the three laws: %d (of %d possible); force's law: %d\n", sizes, 3 * (2 + 2 * 5),
                mind.belief("force").size());
    check(sizes < 3 * 12, "the laws dropped the modes the data does not need");

    std::printf("4. on a known pattern the network is rarely solved; a change wakes it up\n");
    const int solves0 = mind.solves(), skipped0 = mind.skipped();
    for (int t = 64; t < 128; ++t)
        mind.step(t, beat(t));
    const int solves1 = mind.solves() - solves0, skipped1 = mind.skipped() - skipped0;
    std::printf("     16 more bars: %d solves, %d beats answered by the views\n", solves1, skipped1);
    check(skipped1 > solves1 * 3, "most beats answered without a solve");
    {
        const Step s = mind.step(128, beat(128));
        const double lt = loudness_of(Force[0], Palm[0]);
        std::printf("     a skipped beat's loudness: %.4f (true %.4f)\n", s.result["loudness"], lt);
        check(std::abs(std::log10(s.result["loudness"] / lt)) < 0.02, "the views' loudness matches the law");
    }
    {
        const Step s = mind.step(129, beat(129, 0.6)); // the player hits beat 2 much harder
        std::printf("     beat 129 played harder: solved=%d, loudness %.3f (true %.3f)\n", (int)s.solved, s.result["loudness"],
                    loudness_of(Force[1] + 0.6, Palm[1]));
        check(s.solved, "the surprise is solved by the network");
        check(std::abs(std::log10(s.result["loudness"] / loudness_of(Force[1] + 0.6, Palm[1]))) < 0.05,
              "and the network, not the belief, has the last word (within 0.05 dex)");
    }

    std::printf("5. the views: who each node still pays attention to\n");
    for (const char *n : {"force", "palm", "loudness"})
    {
        std::printf("     %s ->", n);
        for (auto &w : mind.attends(n))
            std::printf(" %s", w.c_str());
        std::printf("\n");
    }
    auto who = mind.attends("loudness");
    check(std::find(who.begin(), who.end(), "force") != who.end(), "loudness looks at force");

    std::printf("6. the player changes the pattern for good: the laws relearn, then rest again\n");
    {
        static const double NewForce[4] = {0.5, 0.5, -0.5, 0.25};
        auto played = [](int t) {
            return std::map<std::string, Measurement>{{"force", {NewForce[t % 4], Sigma}}, {"palm", {Palm[t % 4], Sigma}}};
        };
        int first = 0, last = 0;
        for (int t = 132; t < 132 + 128; ++t)
        {
            const bool solved = mind.step(t, played(t)).solved;
            if (t < 132 + 32)
                first += solved;
            if (t >= 132 + 96)
                last += solved;
        }
        std::printf("     solves in the first 8 bars: %d, in the last 8: %d\n", first, last);
        const double f = mind.recall("force", 132 + 130);
        std::printf("     next beat's force: %+.3f (new pattern %+.3f); force's law holds %d numbers\n", f, NewForce[(132 + 130) % 4],
                    mind.belief("force").size());
        check(last < first, "the surprise fades as the new pattern is learned");
        check(std::abs(f - NewForce[(132 + 130) % 4]) < 0.05, "the new pattern is predicted");
    }

    std::printf("7. same inputs, same beliefs (no chance anywhere)\n");
    {
        Network n2;
        build(n2);
        Mind m2(n2, settings());
        m2.attach("force", true);
        m2.attach("palm", true);
        m2.attach("loudness");
        for (int t = 0; t < 128; ++t)
            m2.step(t, beat(t));
        m2.step(128, beat(128));
        m2.step(129, beat(129, 0.6));
        static const double NewForce[4] = {0.5, 0.5, -0.5, 0.25};
        for (int t = 132; t < 132 + 128; ++t)
            m2.step(t, {{"force", {NewForce[t % 4], Sigma}}, {"palm", {Palm[t % 4], Sigma}}});
        check(m2.recall("force", 200) == mind.recall("force", 200) && m2.solves() == mind.solves(), "two runs agree to the bit");
    }

    std::printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
    return failures ? 1 : 0;
}
