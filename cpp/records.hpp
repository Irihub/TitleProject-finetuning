// Behaviour records for M3 (behaviour-matching quantization).
//
// All three chosen configs use snn_reset_between_steps=true. The network is
// fastReset() before every env step, and synapses are stateless, so one env step
// is an independent "input -> output spikes -> action" evaluation. A record
// stores that step's network input exactly as the task's runEpisode() fed it:
// spike trains (ttfs/rate/poisson) or per-step currents (small/large/current).
// Replaying the input on a different weight vector gives that network's output
// on the SAME state (open-loop, teacher-forced on the reference trajectory),
// which is the standard PTQ calibration setting.
#pragma once

#include <core/network.hpp>

#include <vector>

namespace ft {

struct StepRec {
    std::vector<std::vector<double>> spikes;   // spike path: spike times per input channel
    std::vector<double>              currents; // current path: one current per channel (empty = spike path)
    std::vector<std::vector<double>> out;      // reference output spike times per output neuron
    std::vector<double>              action;   // reference decoded action (1 or 2 values)
};

struct EpisodeRec {
    std::vector<StepRec> steps;
    double shaped = 0.0, orig = 0.0;
};

// The inner window loop of every Snn<Task>Task::runEpisode() (per-synapse
// branch), with the input taken from a record: inject, step, collect output
// spikes. nOut = number of output neurons the task's decoder reads.
inline std::vector<std::vector<double>> runWindow(Network& net, const StepRec& in,
                                                  int windowSteps, int nOut) {
    std::vector<std::vector<double>> out(nOut);
    const bool spikePath = in.currents.empty();
    for (int t = 0; t < windowSteps; ++t) {
        if (spikePath) net.applyInputSpikes(in.spikes, net.getCurrentTime());
        else           net.setInputCurrents(in.currents);
        net.step();
        const auto o = net.getOutputSpikes();
        for (int k = 0; k < nOut && k < static_cast<int>(o.size()); ++k)
            if (o[k]) out[k].push_back(static_cast<double>(t));
    }
    return out;
}

}  // namespace ft
