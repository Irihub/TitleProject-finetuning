// ft_eval_server_<task> — batch evaluator for the fine-tuning drivers.
//
// It loads one saved WANN network (*.out, plus its .wi) and the SAME config used
// to train it (-d base.json -p overrides.json). Then it answers requests on
// stdin/stdout, so a Python optimiser can drive it without paying process
// start-up costs per generation.
//
// It only evaluates. It never trains or changes the topology. Episodes reuse
// og-wann-cpp's Snn<Task>Task::evalEpisodes / evalEpisodesPerSynapse unchanged.
//
// Usage:
//   ft_eval_server_car -f net.out -d p/car_snn.json [-p overrides.json] [-w wi]
//
// Start-up: prints ONE JSON line describing the network:
//   {"task":..., "n_nodes":N, "n_conn":n, "conns":[[src,dst,exc],...],
//    "weight_vals":[...], "wi":wi, "shared_weight":w, "threads":T,
//    "window_ms":W, "reset_between_steps":b, "action_kind":"discrete"|"continuous"}
// "conns" lists the enabled connections in the same (i,j) order that
// buildNetwork() calls addSynapse. Every request below uses this order.
//
// Requests (one header line each; all numbers are ASCII):
//   PS <nCand> <nEps> <baseSeed>    per-synapse magnitudes. It is followed by
//                                   nCand lines with n_conn magnitudes each
//                                   (|.| is used; the sign comes from the genome).
//   SW <nCand> <nEps> <baseSeed>    shared weight. It is followed by ONE line
//                                   with nCand weights.
//     Reply: nCand lines "<nEps shaped> <nEps original>", then
//     "OK <wall_seconds> <episodes>".
//     Episode e of every candidate uses episode seed baseSeed+e, so candidates in
//     one request are compared on common random numbers. With
//     baseSeed = s*10000 + wi*100, SW reproduces the episodes that
//     wann_eval_weights_<task> --episode-detail reports for seed s.
//
//   REC <slot> <nEps> <baseSeed>    (M3) record the behaviour of ONE reference
//                                   network (1 line of n_conn magnitudes): every
//                                   env step's network input, output spikes and
//                                   action, stored in memory under <slot>.
//     Reply: line 1 "<nEps shaped> <nEps original>" from the recorder; line 2 the
//     same from evalEpisodesPerSynapse() on the same seeds (they must be equal:
//     this checks the recorder copy); then "OK <wall_seconds> <n_steps>".
//   BM <slot> <nCand>               (M3) behaviour mismatch of nCand candidates
//                                   (nCand lines of n_conn magnitudes) against
//                                   the reference stored in <slot>. Each recorded
//                                   step is replayed open-loop.
//     Reply: nCand lines "<n_steps> <act_mismatch> <act_l1> <count_l1> <first_l1>":
//       act_mismatch  steps whose decoded action differs from the reference
//       act_l1        sum over steps and action dims of |a - a_ref|
//       count_l1      sum over steps and outputs of |spike count - reference|
//       first_l1      sum over steps and outputs of |first-spike time - reference|
//                     (no spike = window length)
//     then "OK <wall_seconds> <steps_simulated>".
//   QUIT
// Errors: "ERR <message>" on stdout. The server keeps running.
//
// Build note: the task's .cpp is #included below (unity build) instead of being
// compiled separately, so the M3 recorders can reuse its file-local helpers
// (makeEncoder, decodeActions, env type aliases). The task HEADER is included
// with `private` mapped to `public`, so the recorders read the task's own
// config fields (windowMs_, encoder_, ...) and call its own buildNetwork()
// instead of re-deriving them. Nothing in og-wann-cpp is modified.

// Everything the task header includes, first, so the access macro below only
// affects the task class itself.
#include "wann/Hyperparams.h"
#include "wann/Ind.h"
#include "wann/SnnConfig.h"
#include "wann/Task.h"
#include <core/network.hpp>

#include <array>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#define private public
#if defined(FT_TASK_ACROBOT)
#include "wann/SnnAcrobotTask.h"
#elif defined(FT_TASK_DISC_MC)
#include "wann/SnnDiscMCTask.h"
#else
#include "wann/SnnCarTask.h"
#endif
#undef private

#include "records.hpp"

#if defined(FT_TASK_ACROBOT)
#include "../../og-wann-cpp/src/SnnAcrobotTask.cpp"
#include "record_acrobot.inc"
using Task = wann::SnnAcrobotTask;
static const char* TASK_NAME = "acrobot";
#elif defined(FT_TASK_DISC_MC)
#include "../../og-wann-cpp/src/SnnDiscMCTask.cpp"
#include "record_disc_mc.inc"
using Task = wann::SnnDiscMCTask;
static const char* TASK_NAME = "disc_mc";
#else
#include "../../og-wann-cpp/src/SnnCarTask.cpp"
#include "record_car.inc"
using Task = wann::SnnCarTask;
static const char* TASK_NAME = "car";
#endif

#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {

struct Conn { int pos, src, dst; bool exc; };

// Same loop as Snn<Task>Task::buildNetwork(wVec, aVec) and og-wann-cpp's
// nominalConnections() / enabledConnections(). Keep in sync if that loop changes.
std::vector<Conn> enabledConnections(const std::vector<double>& wVec) {
    const int N = static_cast<int>(std::lround(std::sqrt(static_cast<double>(wVec.size()))));
    std::vector<Conn> conns;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            if (i == j) continue;
            const double w = wVec[i * N + j];
            if (w != 0.0) conns.push_back({i * N + j, i, j, w > 0.0});
        }
    return conns;
}

void reply(const std::string& s) {
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
}

std::string fmt(double x) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", x);
    return buf;
}

// Reads nCand lines of nConn magnitudes into the N*N layout (|.|).
bool readMags(long nCand, const std::vector<Conn>& conns, size_t layoutSize,
              std::vector<std::vector<double>>& mags) {
    mags.assign(nCand, std::vector<double>(layoutSize, 0.0));
    std::string line;
    for (long c = 0; c < nCand; ++c) {
        if (!std::getline(std::cin, line)) return false;
        std::istringstream ls(line);
        for (const auto& k : conns) {
            double v;
            if (!(ls >> v) || !std::isfinite(v)) return false;
            mags[c][k.pos] = std::fabs(v);
        }
    }
    return true;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::string netFile, cfgFile, ovrFile;
    int wi = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-f" && i + 1 < argc) netFile = argv[++i];
        else if (a == "-d" && i + 1 < argc) cfgFile = argv[++i];
        else if (a == "-p" && i + 1 < argc) ovrFile = argv[++i];
        else if (a == "-w" && i + 1 < argc) wi = std::stoi(argv[++i]);
        else {
            std::cerr << "usage: " << argv[0] << " -f net.out -d base.json [-p override.json] [-w wi]\n";
            return 2;
        }
    }
    if (netFile.empty() || cfgFile.empty()) {
        std::cerr << "missing -f or -d\n";
        return 2;
    }

    wann::Hyperparams hyp;
    std::vector<double> wVec;
    std::vector<int> aVec;
    try {
        hyp = wann::loadHyp(cfgFile);
        if (!ovrFile.empty()) wann::updateHyp(hyp, ovrFile);
        auto [w, ac, key] = wann::importNet(netFile);
        wVec = std::move(w);
        aVec = std::move(ac);
        (void)key;
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << '\n';
        return 1;
    }
    if (wi < 0) {
        std::ifstream wif(netFile.substr(0, netFile.rfind('.')) + ".wi");
        if (!(wif >> wi)) wi = -1;
    }
    if (wi >= Task::N_WEIGHTS) {
        std::cerr << "weight index out of range: " << wi << '\n';
        return 1;
    }

    const Task task(hyp);
    const auto conns = enabledConnections(wVec);
    const int nConn = static_cast<int>(conns.size());
    const int nNodes = static_cast<int>(std::lround(std::sqrt(static_cast<double>(wVec.size()))));
    const int windowSteps = static_cast<int>(task.windowMs_);
    const int nOutRead = wann::ftrec::outputsRead(task);

    {
        std::ostringstream h;
        h << "{\"task\":\"" << TASK_NAME << "\",\"net\":\"" << netFile << "\",\"n_nodes\":" << nNodes
          << ",\"n_conn\":" << nConn << ",\"conns\":[";
        for (int k = 0; k < nConn; ++k)
            h << (k ? "," : "") << '[' << conns[k].src << ',' << conns[k].dst << ','
              << (conns[k].exc ? 1 : 0) << ']';
        h << "],\"weight_vals\":[";
        // task.weightVal(k): the config's alg_weight_vals if set, else the compiled WEIGHT_VALS
        // (og-wann-cpp 2026-11-26; e.g. the *_w3 runs use a non-compiled table).
        for (int k = 0; k < Task::N_WEIGHTS; ++k) h << (k ? "," : "") << fmt(task.weightVal(k));
        h << "],\"wi\":" << wi << ",\"shared_weight\":"
          << (wi >= 0 ? fmt(task.weightVal(wi)) : std::string("null"))
          << ",\"threads\":" << omp_get_max_threads()
          << ",\"window_ms\":" << fmt(task.windowMs_)
          << ",\"reset_between_steps\":" << (task.resetBetweenSteps_ ? "true" : "false")
          << ",\"action_kind\":\"" << wann::ftrec::actionKind(task) << "\"}\n";
        reply(h.str());
    }

    std::map<long, std::vector<ft::EpisodeRec>> slots;   // M3 behaviour records

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream hs(line);
        std::string cmd;
        hs >> cmd;
        if (cmd.empty()) continue;
        if (cmd == "QUIT") break;

        // ------------------------------------------------------------ PS / SW
        if (cmd == "PS" || cmd == "SW") {
            long nCand = 0, nEps = 0;
            long long baseSeed = 0;
            if (!(hs >> nCand >> nEps >> baseSeed) || nCand < 1 || nEps < 1 || baseSeed < 0 ||
                baseSeed + nEps > 2147483647LL) {
                reply("ERR bad request header: " + line + "\n");
                continue;
            }
            const bool perSyn = (cmd == "PS");
            std::vector<std::vector<double>> mags;   // PS: full N*N layout per candidate
            std::vector<double> sw;                  // SW: one weight per candidate
            bool ok = true;
            if (perSyn) {
                ok = readMags(nCand, conns, wVec.size(), mags);
            } else {
                if (!std::getline(std::cin, line)) ok = false;
                std::istringstream ls(line);
                sw.resize(nCand);
                for (long c = 0; c < nCand && ok; ++c)
                    if (!(ls >> sw[c]) || !std::isfinite(sw[c])) ok = false;
            }
            if (!ok) {
                reply("ERR bad payload for " + cmd + "\n");
                continue;
            }

            std::vector<double> shaped(nCand * nEps), orig(nCand * nEps);
            const auto t0 = std::chrono::steady_clock::now();
            const long total = nCand * nEps;
            // One task per (candidate, episode). Dynamic schedule because episode
            // lengths differ a lot (early termination).
            #pragma omp parallel for schedule(dynamic, 1)
            for (long idx = 0; idx < total; ++idx) {
                const long c = idx / nEps, e = idx % nEps;
                const int seed = static_cast<int>(baseSeed + e);
                const auto r = perSyn ? task.evalEpisodesPerSynapse(wVec, aVec, mags[c], 1, seed)
                                      : task.evalEpisodes(wVec, aVec, sw[c], 1, seed);
                shaped[idx] = r.first[0];
                orig[idx]   = r.second[0];
            }
            const double secs = seconds_since(t0);

            std::string out;
            out.reserve(static_cast<size_t>(total) * 2 * 24 + 64);
            for (long c = 0; c < nCand; ++c) {
                for (long e = 0; e < nEps; ++e) { out += fmt(shaped[c * nEps + e]); out += ' '; }
                for (long e = 0; e < nEps; ++e) {
                    out += fmt(orig[c * nEps + e]);
                    out += (e + 1 < nEps ? ' ' : '\n');
                }
            }
            out += "OK " + fmt(secs) + " " + std::to_string(total) + "\n";
            reply(out);
            continue;
        }

        // ---------------------------------------------------------------- REC
        if (cmd == "REC") {
            long slot = 0, nEps = 0;
            long long baseSeed = 0;
            if (!(hs >> slot >> nEps >> baseSeed) || nEps < 1 || baseSeed < 0 ||
                baseSeed + nEps > 2147483647LL) {
                reply("ERR bad request header: " + line + "\n");
                continue;
            }
            std::vector<std::vector<double>> mags;
            if (!readMags(1, conns, wVec.size(), mags)) {
                reply("ERR bad payload for REC\n");
                continue;
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<ft::EpisodeRec> recs(nEps);
            std::vector<double> refS(nEps), refO(nEps);
            // Even indices record, odd indices run the original code as a check.
            #pragma omp parallel for schedule(dynamic, 1)
            for (long idx = 0; idx < 2 * nEps; ++idx) {
                const long e = idx / 2;
                const int seed = static_cast<int>(baseSeed + e);
                if (idx % 2 == 0) {
                    Network net = task.buildNetwork(wVec, aVec, &mags[0]);
                    recs[e] = wann::ftrec::recordEpisode(task, net, seed);
                } else {
                    const auto r = task.evalEpisodesPerSynapse(wVec, aVec, mags[0], 1, seed);
                    refS[e] = r.first[0];
                    refO[e] = r.second[0];
                }
            }
            const double secs = seconds_since(t0);
            long nSteps = 0;
            std::string out;
            for (long e = 0; e < nEps; ++e) { out += fmt(recs[e].shaped); out += ' '; }
            for (long e = 0; e < nEps; ++e) { out += fmt(recs[e].orig); out += (e + 1 < nEps ? ' ' : '\n'); }
            for (long e = 0; e < nEps; ++e) { out += fmt(refS[e]); out += ' '; }
            for (long e = 0; e < nEps; ++e) { out += fmt(refO[e]); out += (e + 1 < nEps ? ' ' : '\n'); }
            for (const auto& r : recs) nSteps += static_cast<long>(r.steps.size());
            slots[slot] = std::move(recs);
            out += "OK " + fmt(secs) + " " + std::to_string(nSteps) + "\n";
            reply(out);
            continue;
        }

        // ----------------------------------------------------------------- BM
        if (cmd == "BM") {
            long slot = 0, nCand = 0;
            if (!(hs >> slot >> nCand) || nCand < 1) {
                reply("ERR bad request header: " + line + "\n");
                continue;
            }
            std::vector<std::vector<double>> mags;
            if (!readMags(nCand, conns, wVec.size(), mags)) {
                reply("ERR bad payload for BM\n");
                continue;
            }
            const auto it = slots.find(slot);
            if (it == slots.end()) {
                reply("ERR no recording in slot " + std::to_string(slot) + "\n");
                continue;
            }
            const auto& recs = it->second;
            const long nE = static_cast<long>(recs.size());
            const long total = nCand * nE;
            // Per (candidate, episode): n_steps, act_mismatch, act_l1, count_l1, first_l1
            std::vector<std::array<double, 5>> acc(total, {0, 0, 0, 0, 0});
            const auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(dynamic, 1)
            for (long idx = 0; idx < total; ++idx) {
                const long c = idx / nE, e = idx % nE;
                Network net = task.buildNetwork(wVec, aVec, &mags[c]);
                net.fastReset();
                auto& a = acc[idx];
                for (const auto& st : recs[e].steps) {
                    if (task.resetBetweenSteps_) net.fastReset();
                    const auto out = ft::runWindow(net, st, windowSteps, nOutRead);
                    const auto act = wann::ftrec::decodeStep(task, out);
                    a[0] += 1.0;
                    double l1 = 0.0;
                    for (size_t k = 0; k < act.size(); ++k) l1 += std::fabs(act[k] - st.action[k]);
                    a[1] += (l1 > 0.0) ? 1.0 : 0.0;
                    a[2] += l1;
                    for (int k = 0; k < nOutRead; ++k) {
                        a[3] += std::fabs(static_cast<double>(out[k].size()) -
                                          static_cast<double>(st.out[k].size()));
                        const double f  = out[k].empty()    ? windowSteps : out[k][0];
                        const double fr = st.out[k].empty() ? windowSteps : st.out[k][0];
                        a[4] += std::fabs(f - fr);
                    }
                }
            }
            const double secs = seconds_since(t0);
            std::string out;
            double simulated = 0.0;
            for (long c = 0; c < nCand; ++c) {
                std::array<double, 5> s{0, 0, 0, 0, 0};
                for (long e = 0; e < nE; ++e)
                    for (int k = 0; k < 5; ++k) s[k] += acc[c * nE + e][k];
                simulated += s[0];
                for (int k = 0; k < 5; ++k) { out += fmt(s[k]); out += (k < 4 ? ' ' : '\n'); }
            }
            out += "OK " + fmt(secs) + " " + fmt(simulated) + "\n";
            reply(out);
            continue;
        }

        reply("ERR unknown request: " + line + "\n");
    }
    return 0;
}
