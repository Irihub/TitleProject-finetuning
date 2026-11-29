// Recorder for SnnDiscMCTask. Included by eval_server.cpp AFTER og-wann-cpp's
// src/SnnDiscMCTask.cpp (unity build). recordEpisode() is a COPY of
// SnnDiscMCTask::runEpisode() (per-synapse branch) with record hooks; the
// server checks it on every REC request against evalEpisodesPerSynapse().
// Keep in sync with runEpisode().

namespace wann {
namespace ftrec {

inline int outputsRead(const SnnDiscMCTask&) { return SnnDiscMCTask::N_ACTIONS; }
inline const char* actionKind(const SnnDiscMCTask&) { return "discrete"; }

inline std::vector<double> decodeStep(const SnnDiscMCTask& task,
                                      const std::vector<std::vector<double>>& multi_spikes) {
    constexpr int N_ACTIONS = SnnDiscMCTask::N_ACTIONS;
    const RLDecoder::DecodingType disc_type = (task.decoder_ == SnnDecoder::VOTING)
        ? RLDecoder::DecodingType::VOTING
        : RLDecoder::DecodingType::WINNER_TAKES_ALL;
    RLDecoder disc_decoder(disc_type, task.windowMs_, 5);
    int winner;
    if (task.decoder_ == SnnDecoder::FIRST_SPIKE) {
        winner = N_ACTIONS / 2;
        double earliest = task.windowMs_ + 1.0;
        for (int a = 0; a < N_ACTIONS; ++a)
            if (!multi_spikes[a].empty() && multi_spikes[a][0] < earliest) {
                earliest = multi_spikes[a][0];
                winner = a;
            }
    } else {
        winner = disc_decoder.decodeDiscreteAction(multi_spikes);
    }
    return {static_cast<double>(winner)};
}

inline ft::EpisodeRec recordEpisode(const SnnDiscMCTask& task, Network& net, long long episodeSeed) {
    const int nInput_ = task.nInput_;
    const SnnEncoder encoder_ = task.encoder_;
    const double windowMs_ = task.windowMs_;

    ft::EpisodeRec rec;
    DEVICE device;
    Env env;
    Env::Parameters params;
    RNG rng;
    rlt::init(device, rng, static_cast<typename DEVICE::index_t>(episodeSeed));
    rlt::initial_parameters(device, env, params);

    rlt::rl::environments::mountain_car::Observation<TI> obs_type;
    ObsMatrix obs_mat;
    ActMatrix action_mat;

    Env::State state, next_state;
    rlt::sample_initial_state(device, env, params, state, rng);

    const int window_steps = static_cast<int>(windowMs_);
    const int n_channels   = nInput_ + 1;
    constexpr double DT    = 1.0;
    auto enc = makeEncoder(encoder_, static_cast<uint32_t>(episodeSeed) ^ 0xDEADBEEFu, task.ttfsThreshold_);

    double total_shaped = 0.0, total_original = 0.0;
    for (int step = 0; step < EPISODE_STEPS; ++step) {
        rlt::observe(device, env, params, state, obs_type, obs_mat, rng);
        const double pos        = rlt::get(obs_mat, 0, 0);
        const double vel        = rlt::get(obs_mat, 0, 1);
        const double phi_before = std::sin(3.0 * pos);

        if (task.resetBetweenSteps_) net.fastReset();

        ft::StepRec sr;
        if (encoder_ != SnnEncoder::CURRENT && encoder_ != SnnEncoder::SMALL) {
            std::vector<double> norm(n_channels, 0.0);
            norm[0] = 1.0;
            if (nInput_ >= 1) norm[1] = (pos - POS_MIN) / (POS_MAX - POS_MIN);
            if (nInput_ >= 2) norm[2] = (vel + VEL_MAX) / (2.0 * VEL_MAX);
            sr.spikes.resize(n_channels);
            for (int ch = 0; ch < n_channels; ++ch)
                sr.spikes[ch] = enc->encode(std::clamp(norm[ch], 0.0, 1.0), windowMs_, DT);
        } else {
            std::vector<double> currents(n_channels, 0.0);
            currents[0] = SnnDiscMCTask::BIAS_CURRENT;
            if (encoder_ == SnnEncoder::SMALL) {
                RLEncoder rl_enc(RLEncoder::EncodingType::SMALL, 100.0, 5, 1);
                const int n_obs = nInput_ / 2;
                std::vector<double> obs_vals;
                for (int i = 0; i < std::min(n_obs, 2); ++i)
                    obs_vals.push_back(i == 0 ? pos : vel);
                const auto enc_currents = rl_enc.encodeObservationSmall(obs_vals);
                for (size_t i = 0; i < enc_currents.size() && i + 1 < static_cast<size_t>(n_channels); ++i)
                    currents[i + 1] = enc_currents[i];
            } else {
                if (nInput_ >= 1) currents[1] = (pos - POS_MIN) / (POS_MAX - POS_MIN) * 20.0;
                if (nInput_ >= 2) currents[2] = (vel + VEL_MAX) / (2.0 * VEL_MAX) * 20.0;
            }
            sr.currents = std::move(currents);
        }

        sr.out    = ft::runWindow(net, sr, window_steps, outputsRead(task));
        sr.action = decodeStep(task, sr.out);

        const double force = sr.action[0] - 1.0;
        rlt::set(action_mat, 0, 0, force);
        rlt::step(device, env, params, state, action_mat, next_state, rng);

        const double phi_after = std::sin(3.0 * next_state.position);
        total_shaped   += -1.0 + task.rewardShapingScale_ * (phi_after - phi_before);
        total_original += -1.0;
        state = next_state;
        rec.steps.push_back(std::move(sr));

        if (rlt::terminated(device, env, params, state, rng)) break;
    }
    rec.shaped = total_shaped;
    rec.orig   = total_original;
    return rec;
}

}  // namespace ftrec
}  // namespace wann
