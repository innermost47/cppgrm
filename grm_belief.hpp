// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Anthony Charretier
//
// Global Relational Model - beliefs (header only, depends only on grm.hpp, which it does not change).
//
// A node is not only a value: it holds a belief, a law of its value in time, learned from what the
// network has found for it. The law can be read at any time: the present (a prediction), the past
// (a memory, simplified as it ages), the future (what it imagines). Each node also holds a view of
// the network around it: a small learned sketch of how its value follows the others' (the few that
// matter), like a person's idea of the people around them.
//
// How it meets the solver: a belief enters a solve as one more measurement (its prediction, with its
// doubt), so grm.hpp is used as it is. After the solve, the belief learns only what the network added
// to it: the solved value with the belief's own prediction taken back out (information form), so it
// never learns from itself. When what is measured falls where the beliefs expected it, the views give
// the answer and the full solve is skipped: the network works on its surprises.
//
// The law: a level, a slow trend, and a bank of periodic modes (cosine and sine pairs) over chosen
// periods, fitted by recursive least squares with forgetting (old data weighs less and less). Modes
// whose amplitude the data no longer supports are dropped: the law simplifies as the data ages. A
// large surprise brings every mode back into play.
//
// Nothing here is drawn by chance: the same inputs give the same beliefs.
#pragma once

#include "grm.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace grm
{

    // ---------------------------------------------------------------------------------------------- recursive least squares
    namespace detail
    {
        // y ~ theta . phi, weighted, with forgetting; features can be switched off (their weight held at zero)
        class Rls
        {
        public:
            Rls() = default;
            Rls(size_t n, double prior_var, double forgetting)
                : n_(n), theta_(n, 0.0), P_(n * n, 0.0), on_(n, true), prior_(prior_var), lambda_(forgetting)
            {
                for (size_t i = 0; i < n; ++i)
                    P_[i * n + i] = prior_var;
            }
            size_t size() const { return n_; }
            const std::vector<double> &theta() const { return theta_; }
            bool on(size_t i) const { return on_[i]; }

            double predict(const std::vector<double> &phi) const
            {
                double s = 0.0;
                for (size_t i = 0; i < n_; ++i)
                    if (on_[i])
                        s += theta_[i] * phi[i];
                return s;
            }
            // phi' P phi: how uncertain the prediction is, from the coefficients' uncertainty
            double spread(const std::vector<double> &phi) const
            {
                double s = 0.0;
                for (size_t i = 0; i < n_; ++i)
                {
                    if (!on_[i])
                        continue;
                    double row = 0.0;
                    for (size_t j = 0; j < n_; ++j)
                        if (on_[j])
                            row += P_[i * n_ + j] * phi[j];
                    s += phi[i] * row;
                }
                return std::max(s, 0.0);
            }
            // one observation y of the features phi, with variance var
            void update(const std::vector<double> &phi, double y, double var)
            {
                std::vector<double> Pphi(n_, 0.0);
                for (size_t i = 0; i < n_; ++i)
                {
                    if (!on_[i])
                        continue;
                    for (size_t j = 0; j < n_; ++j)
                        if (on_[j])
                            Pphi[i] += P_[i * n_ + j] * phi[j];
                }
                double denom = lambda_ * var;
                for (size_t i = 0; i < n_; ++i)
                    if (on_[i])
                        denom += phi[i] * Pphi[i];
                if (!(denom > 0.0))
                    return;
                const double err = y - predict(phi);
                for (size_t i = 0; i < n_; ++i)
                    if (on_[i])
                        theta_[i] += Pphi[i] / denom * err;
                for (size_t i = 0; i < n_; ++i)
                {
                    if (!on_[i])
                        continue;
                    for (size_t j = 0; j < n_; ++j)
                        if (on_[j])
                            P_[i * n_ + j] = (P_[i * n_ + j] - Pphi[i] * Pphi[j] / denom) / lambda_;
                }
                // what is forgotten cannot make the coefficients more uncertain than knowing nothing
                for (size_t i = 0; i < n_; ++i)
                    if (on_[i] && P_[i * n_ + i] > prior_)
                    {
                        const double shrink = std::sqrt(prior_ / P_[i * n_ + i]);
                        for (size_t j = 0; j < n_; ++j)
                        {
                            P_[i * n_ + j] *= shrink;
                            P_[j * n_ + i] *= shrink;
                        }
                    }
            }
            void off(size_t i)
            {
                on_[i] = false;
                theta_[i] = 0.0;
                for (size_t j = 0; j < n_; ++j)
                    P_[i * n_ + j] = P_[j * n_ + i] = 0.0;
            }
            void back(size_t i)
            {
                if (on_[i])
                    return;
                on_[i] = true;
                P_[i * n_ + i] = prior_;
            }
            double variance(size_t i) const { return P_[i * n_ + i]; }
            // every coefficient becomes free again (as uncertain as before any data), keeping its value
            // as a starting point
            void reopen()
            {
                std::fill(P_.begin(), P_.end(), 0.0);
                for (size_t i = 0; i < n_; ++i)
                {
                    on_[i] = true;
                    P_[i * n_ + i] = prior_;
                }
            }

        private:
            size_t n_ = 0;
            std::vector<double> theta_, P_;
            std::vector<bool> on_;
            double prior_ = 1e6, lambda_ = 1.0;
        };
    } // namespace detail

    // ---------------------------------------------------------------------------------------------- belief: a law in time
    struct BeliefSettings
    {
        std::vector<double> periods;  // the periods its modes may take (in the time unit of the caller)
        double forgetting = 0.98;     // per observation: how fast the old weighs less
        double horizon = 64.0;        // time scale of the slow trend
        double keep = 3.0;            // a mode stays while its amplitude is above keep x its own doubt
        double surprise = 4.0;        // beyond this many sigmas, every mode comes back into play
        double prior = 100.0;         // variance of a coefficient before any data
        int settle = 3;               // observations per number of the law before modes may be dropped
    };

    class Belief
    {
    public:
        Belief() = default;
        explicit Belief(const BeliefSettings &s) : s_(s), rls_(2 + 2 * s.periods.size(), s.prior, s.forgetting) {}

        // the law at a time: the value (in the solver's space: log10 for positive nodes) and its doubt
        double at(double t) const { return rls_.predict(features(t)); }
        double doubt(double t) const
        {
            const double coefficient = rls_.spread(features(t));
            const double away = learned_ ? std::max(0.0, std::abs(t - last_) - 1.0) / s_.horizon : 0.0;
            return std::sqrt(noise_ + coefficient) * (1.0 + away);
        }
        bool knows() const { return learned_ >= settled(); }
        // settled: no surprise has reopened the law for a while (a law still relearning is not trusted alone)
        bool calm() const { return knows() && fresh_ >= settled(); }
        int learned() const { return learned_; }

        // how many numbers the law holds now (its memory's size)
        int size() const
        {
            int n = 0;
            for (size_t i = 0; i < rls_.size(); ++i)
                n += rls_.on(i) ? 1 : 0;
            return n;
        }

        // one thing the network found: value y at time t, with variance var
        void learn(double t, double y, double var)
        {
            const auto phi = features(t);
            const double predicted = rls_.predict(phi), spread = rls_.spread(phi);
            const double err = y - predicted;
            if (knows() && err * err > s_.surprise * s_.surprise * (noise_ + spread + var))
            {
                rls_.reopen(); // surprise: every way of changing is possible again
                fresh_ = 0;    // and the law gets time to find which before it simplifies
            }
            rls_.update(phi, y, var + noise_);
            // what the law, once updated, still does not explain beyond the measurement itself: the world's
            // own unrest (read after the update, so a law still learning does not take its ignorance for noise)
            const double left = y - rls_.predict(phi);
            const double unexplained = std::max(0.0, left * left - var);
            noise_ = learned_ ? 0.9 * noise_ + 0.1 * unexplained : unexplained;
            (void)spread;
            last_ = t;
            ++learned_;
            ++fresh_;
            if (fresh_ >= settled())
                simplify();
        }

    private:
        // enough observations to pin every number the law may hold, several times over
        int settled() const { return s_.settle * (int)rls_.size(); }

        std::vector<double> features(double t) const
        {
            std::vector<double> phi(rls_.size());
            phi[0] = 1.0;
            phi[1] = t / s_.horizon;
            for (size_t k = 0; k < s_.periods.size(); ++k)
            {
                const double a = 2.0 * M_PI * t / s_.periods[k];
                phi[2 + 2 * k] = std::cos(a);
                phi[3 + 2 * k] = std::sin(a);
            }
            return phi;
        }

        // a part of the law the data no longer supports is let go: the law becomes simpler. Each part (the
        // trend, each cosine, each sine) is judged alone: a sine the data never sees (period 2 sampled on the
        // beat) must not take its cosine down with it.
        void simplify()
        {
            for (size_t i = 1; i < rls_.size(); ++i)
                if (rls_.on(i) && rls_.theta()[i] * rls_.theta()[i] < s_.keep * s_.keep * rls_.variance(i))
                    rls_.off(i);
        }

        BeliefSettings s_;
        detail::Rls rls_;
        double noise_ = 0.0, last_ = 0.0;
        int learned_ = 0, fresh_ = 0;
    };

    // ---------------------------------------------------------------------------------------------- view: the network as one node sees it
    // A node's sketch of the others: its value as a level plus a weighted sum of theirs (in the solver's
    // space), learned from what the network found. Weights that stay too small to matter are let go,
    // so the sketch keeps only the few that count.
    class View
    {
    public:
        View() = default;
        View(size_t self, size_t nodes, double forgetting, double keep)
            : self_(self), rls_(nodes + 1, 100.0, forgetting), keep_(keep)
        {
            rls_.off(1 + self); // a node does not explain itself by itself
        }
        double expect(const std::vector<double> &x) const { return rls_.predict(features(x)); }
        double doubt(const std::vector<double> &x) const { return std::sqrt(noise_ + rls_.spread(features(x))); }
        void learn(const std::vector<double> &x, double var)
        {
            const auto phi = features(x);
            const double err = x[self_] - rls_.predict(phi), spread = rls_.spread(phi);
            rls_.update(phi, x[self_], var + noise_);
            const double unexplained = std::max(0.0, err * err - var - spread);
            noise_ = seen_ ? 0.9 * noise_ + 0.1 * unexplained : unexplained;
            if (++seen_ >= 16)
                for (size_t j = 1; j < rls_.size(); ++j)
                    if (rls_.on(j) && rls_.theta()[j] * rls_.theta()[j] < keep_ * keep_ * rls_.variance(j))
                        rls_.off(j);
        }
        // the others it still pays attention to
        std::vector<size_t> attends() const
        {
            std::vector<size_t> who;
            for (size_t j = 1; j < rls_.size(); ++j)
                if (rls_.on(j))
                    who.push_back(j - 1);
            return who;
        }
        int seen() const { return seen_; }

    private:
        std::vector<double> features(const std::vector<double> &x) const
        {
            std::vector<double> phi(x.size() + 1);
            phi[0] = 1.0;
            for (size_t j = 0; j < x.size(); ++j)
                phi[j + 1] = x[j];
            return phi;
        }
        size_t self_ = 0;
        detail::Rls rls_;
        double keep_ = 3.0, noise_ = 0.0;
        int seen_ = 0;
    };

    // ---------------------------------------------------------------------------------------------- mind: a network with beliefs
    struct MindSettings
    {
        BeliefSettings belief;
        double view_forgetting = 0.99;
        double view_keep = 3.0;
        double surprise = 3.0;     // a measurement this many sigmas away from what was expected is a surprise
        double widen = 10.0;       // when surprised, how much more loosely every belief is held
        int trust_after = 16;      // full solves before the views may answer alone
        bool skip_when_expected = true;
    };

    struct Step
    {
        Result result;
        bool solved = false; // true: the network was solved; false: the views answered (nothing surprising)
    };

    class Mind
    {
    public:
        Mind(Network &net, const MindSettings &s) : net_(net), s_(s) {}

        // a node gets a belief (lin: a signed node of the network, handled as its value, not its log)
        void attach(const std::string &name, bool lin = false)
        {
            const int i = net_.index(name);
            nodes_.push_back({name, i, lin, Belief(s_.belief), View()});
        }

        // the measurements, with each belief's prediction added as one more (combined by inverse variance
        // with a real measurement of the same node). When the world surprises (a measurement far from what
        // its node expected), that node's belief steps aside and every other belief is held more loosely
        // (its doubt times `widen`): the measurements speak, the beliefs only fill in.
        std::map<std::string, Measurement> with_beliefs(double t, const std::map<std::string, Measurement> &measured,
                                                        std::vector<double> *used = nullptr) const
        {
            auto all = measured;
            const bool surprised = !surprising(t, measured).empty();
            if (used)
                used->assign(net_.size(), 0.0);
            for (auto &n : nodes_)
            {
                if (!n.belief.knows())
                    continue;
                const double mu = n.belief.at(t);
                const double sd = n.belief.doubt(t) * (surprised ? s_.widen : 1.0);
                if (!(sd > 0.0) || !std::isfinite(mu))
                    continue;
                auto it = all.find(n.name);
                if (it == all.end())
                    all[n.name] = {to_value(n, mu), sd};
                else
                {
                    const double xm = to_space(n, it->second.value), sm = it->second.sigma_dex;
                    if (std::abs(xm - mu) > s_.surprise * std::sqrt(sm * sm + sd * sd))
                        continue; // this belief was wrong here: it steps aside
                    const double wm = 1.0 / (sm * sm), wb = 1.0 / (sd * sd);
                    it->second = {to_value(n, (xm * wm + mu * wb) / (wm + wb)), 1.0 / std::sqrt(wm + wb)};
                }
                if (used)
                    (*used)[(size_t)n.index] = sd;
            }
            return all;
        }

        // the measured nodes that fall far from what their belief expected
        std::vector<std::string> surprising(double t, const std::map<std::string, Measurement> &measured) const
        {
            std::vector<std::string> out;
            for (auto &n : nodes_)
            {
                auto it = measured.find(n.name);
                if (it == measured.end() || !n.belief.knows())
                    continue;
                const double d = to_space(n, it->second.value) - n.belief.at(t);
                const double sm = it->second.sigma_dex, sb = n.belief.doubt(t);
                if (std::abs(d) > s_.surprise * std::sqrt(sm * sm + sb * sb))
                    out.push_back(n.name);
            }
            return out;
        }

        // one moment: solve (or, if nothing is surprising, let the views answer), then learn
        Step step(double t, const std::map<std::string, Measurement> &measured)
        {
            Step out;
            if (s_.skip_when_expected && expected(t, measured))
            {
                out.result = imagine(t, measured);
                out.solved = false;
                ++skipped_;
                // only what was really measured is learned (never the mind's own imagination)
                for (auto &n : nodes_)
                {
                    auto it = measured.find(n.name);
                    if (it != measured.end())
                        n.belief.learn(t, to_space(n, it->second.value), it->second.sigma_dex * it->second.sigma_dex);
                }
                return out;
            }
            std::vector<double> used;
            const auto all = with_beliefs(t, measured, &used);
            out.result = net_.solve(all);
            out.solved = true;
            ++solves_;
            learn(t, out.result, used);
            return out;
        }

        // the views' answer: measured nodes as measured, the others from the sketch each holds of the rest
        Result imagine(double t, const std::map<std::string, Measurement> &measured) const
        {
            std::vector<double> x(net_.size(), 0.0);
            std::vector<bool> known(net_.size(), false);
            for (auto &n : nodes_)
            {
                auto it = measured.find(n.name);
                if (it != measured.end())
                {
                    x[(size_t)n.index] = to_space(n, it->second.value);
                    known[(size_t)n.index] = true;
                }
                else
                    x[(size_t)n.index] = n.belief.at(t);
            }
            for (int pass = 0; pass < 3; ++pass)
                for (auto &n : nodes_)
                    if (!known[(size_t)n.index] && n.view.seen() > 0)
                        x[(size_t)n.index] = n.view.expect(x);
            Result r;
            r.values.assign(net_.size(), 0.0);
            r.sigma_dex.assign(net_.size(), 0.0);
            r.uncertainty.assign(net_.size(), 0.0);
            for (auto &n : nodes_)
            {
                const size_t i = (size_t)n.index;
                r.values[i] = to_value(n, x[i]);
                r.sigma_dex[i] = known[i] ? measured.at(n.name).sigma_dex : n.view.doubt(x);
                r.uncertainty[i] = n.lin ? r.sigma_dex[i] : LN10 * r.sigma_dex[i];
                r.by_name[n.name] = r.values[i];
            }
            return r;
        }

        // a node's memory, read at any time (rewound or run ahead), as a value
        double recall(const std::string &name, double t) const
        {
            for (auto &n : nodes_)
                if (n.name == name)
                    return to_value(n, n.belief.at(t));
            throw std::out_of_range("no belief on node " + name);
        }
        const Belief &belief(const std::string &name) const
        {
            for (auto &n : nodes_)
                if (n.name == name)
                    return n.belief;
            throw std::out_of_range("no belief on node " + name);
        }
        // the nodes a node's view still pays attention to
        std::vector<std::string> attends(const std::string &name) const
        {
            for (auto &n : nodes_)
                if (n.name == name)
                {
                    std::vector<std::string> who;
                    for (size_t j : n.view.attends())
                        for (auto &m : nodes_)
                            if ((size_t)m.index == j)
                                who.push_back(m.name);
                    return who;
                }
            throw std::out_of_range("no belief on node " + name);
        }
        int solves() const { return solves_; }
        int skipped() const { return skipped_; }

    private:
        struct Held
        {
            std::string name;
            int index;
            bool lin;
            Belief belief;
            View view;
        };

        static double to_space(const Held &n, double value) { return n.lin ? value : std::log10(value); }
        static double to_value(const Held &n, double x) { return n.lin ? x : std::pow(10.0, x); }

        // are all the measurements where the beliefs expected them?
        bool expected(double t, const std::map<std::string, Measurement> &measured) const
        {
            if (solves_ < s_.trust_after || nodes_.size() != net_.size())
                return false; // the views answer only for a network they all cover, once they have learned
            for (auto &n : nodes_)
                if (n.view.seen() < s_.trust_after)
                    return false;
            for (auto &[name, m] : measured)
            {
                (void)m;
                bool held = false;
                for (auto &h : nodes_)
                    held = held || (h.name == name && h.belief.calm());
                if (!held)
                    return false;
            }
            if (!surprising(t, measured).empty())
                return false;
            return true;
        }

        // learn what the network added: the solved value with the belief's own prediction taken back out
        void learn(double t, const Result &r, const std::vector<double> &used)
        {
            std::vector<double> x(net_.size(), 0.0);
            for (auto &n : nodes_)
                x[(size_t)n.index] = to_space(n, r.values[(size_t)n.index]);
            for (auto &n : nodes_)
            {
                const size_t i = (size_t)n.index;
                const double post = r.sigma_dex[i] > 0 ? r.sigma_dex[i] : 1e-12;
                double info = 1.0 / (post * post), value = x[i];
                if (used[i] > 0.0)
                {
                    const double sd = used[i];
                    const double prior_info = sd > 0 ? 1.0 / (sd * sd) : 0.0;
                    const double data_info = info - prior_info;
                    if (data_info <= 1e-9 * info)
                        continue; // the network added nothing to what the node believed
                    // the prior that went in sat at the belief's prediction (or was merged into a measurement,
                    // which comes to the same in information form)
                    value = (x[i] * info - n.belief.at(t) * prior_info) / data_info;
                    info = data_info;
                }
                n.belief.learn(t, value, 1.0 / info);
            }
            for (auto &n : nodes_)
            {
                if (n.view.seen() == 0 && net_.size() > 0)
                    n.view = View((size_t)n.index, net_.size(), s_.view_forgetting, s_.view_keep);
                const double post = r.sigma_dex[(size_t)n.index];
                n.view.learn(x, std::max(post * post, 1e-12));
            }
        }

        Network &net_;
        MindSettings s_;
        std::vector<Held> nodes_;
        int solves_ = 0, skipped_ = 0;
    };

} // namespace grm
