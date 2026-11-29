// Recorder for SnnAcrobotTask. Included by eval_server.cpp AFTER og-wann-cpp's
// src/SnnAcrobotTask.cpp (unity build). recordEpisode() is a COPY of
// SnnAcrobotTask::runEpisode() (per-synapse branch) with record hooks; the
// server checks it on every REC request against evalEpisodesPerSynapse().
// Keep in sync with runEpisode().

namespace wann {
namespace ftrec {

inline bool usesDiscrete(const SnnAcrobotTask& task) {
    return task.decoder_ == SnnDecoder::VOTING || task.decoder_ == SnnDecoder::RATE_ARGMAX ||
           (task.decoder_ == SnnDecoder::FIRST_SPIKE && task.nOutput_ > 1);
}
inline int outputsRead(const SnnAcrobotTask& task) { return usesDiscrete(task) ? task.nOutput_ : 1; }
inline const char* actionKind(const SnnAcrobotTask& task) {
    return usesDiscrete(task) ? "discrete" : "continuous";
}

inline std::vector<double> decodeStep(const SnnAcrobotTask& task,
                                      const std::vector<std::vector<double>>& multi_spikes) {
    constexpr double MAX_TORQUE = SnnAcrobotTask::MAX_TORQUE;
    const bool use_discrete  = usesDiscrete(task);
    const bool use_rldecoder = !use_discrete && (task.decoder_ != SnnDecoder::SPIKE_COUNT);
    const double windowMs_ = task.windowMs_;
    const int nOutput_ = task.nOutput_;
    double action;
    if (use_discrete) {
        int winner;
        if (task.decoder_ == SnnDecoder::FIRST_SPIKE) {
            winner = nOutput_ / 2;
            double earliest = windowMs_ + 1.0;
            for (int a = 0; a < nOutput_; ++a)
                if (!multi_spikes[a].empty() && multi_spikes[a][0] < earliest) {
                    earliest = multi_spikes[a][0];
                    winner = a;
                }
        } else {
            const RLDecoder::DecodingType disc_type = (task.decoder_ == SnnDecoder::VOTING)
                ? RLDecoder::DecodingType::VOTING : RLDecoder::DecodingType::WINNER_TAKES_ALL;
            RLDecoder disc_decoder(disc_type, windowMs_, 5);
            winner = disc_decoder.decodeDiscreteAction(multi_spikes);
        }
        action = static_cast<double>(winner) - 1.0;
    } else if (use_rldecoder) {
        const RLDecoder::DecodingType dec_type = (task.decoder_ == SnnDecoder::FIRST_SPIKE)
            ? RLDecoder::DecodingType::FIRST_SPIKE : RLDecoder::DecodingType::RATE;
        RLDecoder rl_decoder(dec_type, windowMs_);
        const double val = rl_decoder.decodeContinuousAction(multi_spikes[0]);
        action = (val * 2.0 - 1.0) * MAX_TORQUE;
    } else {
        const double max_spikes = static_cast<double>(static_cast<int>(windowMs_)) / 2.0;
        action = (static_cast<double>(multi_spikes[0].size()) / max_spikes - 1.0) * MAX_TORQUE;
    }
    return {std::clamp(action, -MAX_TORQUE, MAX_TORQUE)};
}

inline ft::EpisodeRec recordEpisode(const SnnAcrobotTask& task, Network& net, long long episodeSeed) {
    const int nInput_ = task.nInput_;
    const SnnEncoder encoder_ = task.encoder_;
    const double windowMs_ = task.windowMs_;
    constexpr double MAX_TORQUE = SnnAcrobotTask::MAX_TORQUE;

    ft::EpisodeRec rec;
    net.fastReset();
    DEVICE device;
    Env env;
    Env::Parameters params;
    RNG rng;
    rlt::init(device, rng, static_cast<typename DEVICE::index_t>(episodeSeed));
    rlt::initial_parameters(device, env, params);

    rlt::rl::environments::acrobot::Observation<TI> obs_type;
    ObsMatrix obs_mat;
    ActMatrix action_mat;

    Env::State state, next_state;
    rlt::sample_initial_state(device, env, params, state, rng);

    constexpr double MAX_VEL_1 = 4.0 * M_PI;
    constexpr double MAX_VEL_2 = 9.0 * M_PI;
    const int window_steps = static_cast<int>(windowMs_);
    const int n_channels   = nInput_ + 1;
    constexpr double DT = 1.0;
    auto enc = makeEncoder(encoder_, static_cast<uint32_t>(episodeSeed) ^ 0xDEADBEEFu, task.ttfsThreshold_);

    double total_shaped = 0.0, total_original = 0.0;
    for (TI step = 0; step < Env::EPISODE_STEP_LIMIT; ++step) {
        rlt::observe(device, env, params, state, obs_type, obs_mat, rng);
        if (task.resetBetweenSteps_) net.fastReset();

        ft::StepRec sr;
        if (encoder_ != SnnEncoder::CURRENT && encoder_ != SnnEncoder::SMALL && encoder_ != SnnEncoder::LARGE) {
            std::vector<double> norm(n_channels, 0.0);
            norm[0] = 1.0;
            if (nInput_ >= 1) norm[1] = (rlt::get(obs_mat, 0, 0) + 1.0) * 0.5;
            if (nInput_ >= 2) norm[2] = (rlt::get(obs_mat, 0, 1) + 1.0) * 0.5;
            if (nInput_ >= 3) norm[3] = (rlt::get(obs_mat, 0, 2) + 1.0) * 0.5;
            if (nInput_ >= 4) norm[4] = (rlt::get(obs_mat, 0, 3) + 1.0) * 0.5;
            if (nInput_ >= 5) norm[5] = (rlt::get(obs_mat, 0, 4) / MAX_VEL_1 + 1.0) * 0.5;
            if (nInput_ >= 6) norm[6] = (rlt::get(obs_mat, 0, 5) / MAX_VEL_2 + 1.0) * 0.5;
            sr.spikes.resize(n_channels);
            for (int ch = 0; ch < n_channels; ++ch)
                sr.spikes[ch] = enc->encode(std::clamp(norm[ch], 0.0, 1.0), windowMs_, DT);
        } else {
            std::vector<double> currents(n_channels, 0.0);
            currents[0] = SnnAcrobotTask::BIAS_CURRENT;
            if (encoder_ == SnnEncoder::SMALL || encoder_ == SnnEncoder::LARGE) {
                const int npv = task.neuronsPerVar_;
                RLEncoder rl_enc(encoder_ == SnnEncoder::SMALL ? RLEncoder::EncodingType::SMALL
                                                               : RLEncoder::EncodingType::LARGE,
                                 100.0, 5, static_cast<size_t>(npv));
                const int n_obs = (encoder_ == SnnEncoder::SMALL) ? nInput_ / 2 : nInput_ / npv;
                std::vector<double> obs_vals;
                for (int i = 0; i < std::min(n_obs, 6); ++i)
                    obs_vals.push_back(rlt::get(obs_mat, 0, i));
                std::vector<double> enc_currents;
                if (encoder_ == SnnEncoder::SMALL) {
                    enc_currents = rl_enc.encodeObservationSmall(obs_vals);
                } else {
                    const std::vector<std::pair<double,double>> all_limits = {
                        {-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0}, {-1.0, 1.0},
                        {-MAX_VEL_1, MAX_VEL_1}, {-MAX_VEL_2, MAX_VEL_2},
                    };
                    enc_currents = rl_enc.encodeObservationLarge(
                        obs_vals, std::vector<std::pair<double,double>>(
                            all_limits.begin(), all_limits.begin() + obs_vals.size()));
                }
                for (size_t i = 0; i < enc_currents.size() && i + 1 < static_cast<size_t>(n_channels); ++i)
                    currents[i + 1] = enc_currents[i];
            } else {
                if (nInput_ >= 1) currents[1] = (rlt::get(obs_mat, 0, 0) + 1.0) * 10.0;
                if (nInput_ >= 2) currents[2] = (rlt::get(obs_mat, 0, 1) + 1.0) * 10.0;
                if (nInput_ >= 3) currents[3] = (rlt::get(obs_mat, 0, 2) + 1.0) * 10.0;
                if (nInput_ >= 4) currents[4] = (rlt::get(obs_mat, 0, 3) + 1.0) * 10.0;
                if (nInput_ >= 5) currents[5] = (rlt::get(obs_mat, 0, 4) / MAX_VEL_1 + 1.0) * 10.0;
                if (nInput_ >= 6) currents[6] = (rlt::get(obs_mat, 0, 5) / MAX_VEL_2 + 1.0) * 10.0;
            }
            sr.currents = std::move(currents);
        }

        sr.out    = ft::runWindow(net, sr, window_steps, outputsRead(task));
        sr.action = decodeStep(task, sr.out);

        rlt::set(action_mat, 0, 0, sr.action[0] / MAX_TORQUE);
        rlt::step(device, env, params, state, action_mat, next_state, rng);
        const double step_r = rlt::reward(device, env, params, state, action_mat, next_state, rng);
        total_original += step_r;
        total_shaped   += step_r;
        if (task.shapingScale_ != 0.0)
            total_shaped += task.shapingScale_ * (
                -std::cos(next_state.theta_1) - std::cos(next_state.theta_1 + next_state.theta_2)
                + std::cos(state.theta_1)     + std::cos(state.theta_1 + state.theta_2));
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
