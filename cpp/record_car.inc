// Recorder for SnnCarTask. Included by eval_server.cpp AFTER og-wann-cpp's
// src/SnnCarTask.cpp (unity build), so the file-local helpers (makeEncoder,
// decodeActions, Env/ObsMatrix aliases) are visible.
//
// recordEpisode() is a COPY of SnnCarTask::runEpisode() (per-synapse branch)
// with record hooks. The window loop is ft::runWindow() and the decoding is
// decodeStep(), which the replay (BM request) also uses. The server checks the
// copy on every REC request: its episode rewards must equal
// evalEpisodesPerSynapse() on the same seeds. Keep in sync with runEpisode().

namespace wann {
namespace ftrec {

inline int outputsRead(const SnnCarTask& task) { return task.nOutput_; }
inline const char* actionKind(const SnnCarTask&) { return "continuous"; }

inline std::vector<double> decodeStep(const SnnCarTask& task,
                                      const std::vector<std::vector<double>>& outSpikes) {
    const RLDecoder::DecodingType dec_type =
        (task.decoder_ == SnnDecoder::FIRST_SPIKE) ? RLDecoder::DecodingType::FIRST_SPIKE :
        (task.decoder_ == SnnDecoder::SPIKE_COUNT) ? RLDecoder::DecodingType::SPIKE_COUNT :
                                                     RLDecoder::DecodingType::RATE;
    RLDecoder rl_decoder(dec_type, task.windowMs_);
    const double max_spikes = static_cast<double>(static_cast<int>(task.windowMs_)) / 2.0;
    auto [throttle, steering] = decodeActions(outSpikes, task.decoder_, rl_decoder, max_spikes,
                                              task.neuronsPerVar_);
    return {throttle, steering};
}

inline ft::EpisodeRec recordEpisode(const SnnCarTask& task, Network& net, long long episodeSeed) {
    const int nInput_ = task.nInput_;
    const SnnEncoder encoder_ = task.encoder_;
    const double windowMs_ = task.windowMs_;

    ft::EpisodeRec rec;
    net.fastReset();
    DEVICE device;
    Env env;
    Env::Parameters params;
    RNG rng;
    rlt::init(device, rng, static_cast<typename DEVICE::index_t>(episodeSeed));
    rlt::init(device, env);
    rlt::initial_parameters(device, env, params);

    rlt::rl::environments::car::ObservationCarTrack<TI> obs_type;
    ObsMatrix obs_mat;
    ActMatrix action_mat;

    Env::State state, next_state;
    rlt::sample_initial_state(device, env, params, state, rng);

    constexpr double BOUND = CarSpec::TRACK_SCALE * 100 / 2.0;
    constexpr double VX_MAX = SnnCarTask::VX_MAX, VY_MAX = SnnCarTask::VY_MAX,
                     OMEGA_MAX = SnnCarTask::OMEGA_MAX;

    const int window_steps = static_cast<int>(windowMs_);
    const int n_channels   = nInput_ + 1;
    constexpr double DT = 1.0;
    auto enc = makeEncoder(encoder_, static_cast<uint32_t>(episodeSeed) ^ 0xDEADBEEFu, task.ttfsThreshold_);

    double total_reward = 0.0;
    for (int step = 0; step < task.episodeSteps_; ++step) {
        rlt::observe(device, env, params, state, obs_type, obs_mat, rng);
        if (task.resetBetweenSteps_) net.fastReset();

        ft::StepRec sr;
        if (encoder_ != SnnEncoder::CURRENT && encoder_ != SnnEncoder::SMALL && encoder_ != SnnEncoder::LARGE) {
            std::vector<double> norm(n_channels, 0.0);
            norm[0] = 1.0;
            if (nInput_ >= 1) norm[1] = (rlt::get(obs_mat, 0, 0) + BOUND) / (2.0 * BOUND);
            if (nInput_ >= 2) norm[2] = (rlt::get(obs_mat, 0, 1) + BOUND) / (2.0 * BOUND);
            if (nInput_ >= 3) norm[3] = (rlt::get(obs_mat, 0, 2) + M_PI) / (2.0 * M_PI);
            if (nInput_ >= 4) norm[4] = (rlt::get(obs_mat, 0, 3) + VX_MAX) / (2.0 * VX_MAX);
            if (nInput_ >= 5) norm[5] = (rlt::get(obs_mat, 0, 4) + VY_MAX) / (2.0 * VY_MAX);
            if (nInput_ >= 6) norm[6] = (rlt::get(obs_mat, 0, 5) + OMEGA_MAX) / (2.0 * OMEGA_MAX);
            if (nInput_ >= 7) norm[7] = rlt::get(obs_mat, 0, 6);
            if (nInput_ >= 8) norm[8] = rlt::get(obs_mat, 0, 7);
            if (nInput_ >= 9) norm[9] = rlt::get(obs_mat, 0, 8);
            sr.spikes.resize(n_channels);
            for (int ch = 0; ch < n_channels; ++ch)
                sr.spikes[ch] = enc->encode(std::clamp(norm[ch], 0.0, 1.0), windowMs_, DT);
        } else {
            std::vector<double> currents(n_channels, 0.0);
            currents[0] = SnnCarTask::BIAS_CURRENT;
            if (encoder_ == SnnEncoder::SMALL || encoder_ == SnnEncoder::LARGE) {
                const int npv = task.neuronsPerVar_;
                RLEncoder rl_enc(encoder_ == SnnEncoder::SMALL ? RLEncoder::EncodingType::SMALL
                                                               : RLEncoder::EncodingType::LARGE,
                                 100.0, 5, static_cast<size_t>(npv));
                const int n_obs = (encoder_ == SnnEncoder::SMALL) ? nInput_ / 2 : nInput_ / npv;
                const double raw_obs[9] = {
                    rlt::get(obs_mat, 0, 0), rlt::get(obs_mat, 0, 1), rlt::get(obs_mat, 0, 2),
                    rlt::get(obs_mat, 0, 3), rlt::get(obs_mat, 0, 4), rlt::get(obs_mat, 0, 5),
                    rlt::get(obs_mat, 0, 6), rlt::get(obs_mat, 0, 7), rlt::get(obs_mat, 0, 8),
                };
                std::vector<double> obs_vals(raw_obs, raw_obs + std::min(n_obs, 9));
                std::vector<double> enc_currents;
                if (encoder_ == SnnEncoder::SMALL) {
                    enc_currents = rl_enc.encodeObservationSmall(obs_vals);
                } else {
                    constexpr std::array<std::pair<double,double>, 9> OBS_LIMITS = {{
                        {-BOUND, BOUND}, {-BOUND, BOUND}, {-M_PI, M_PI},
                        {-VX_MAX, VX_MAX}, {-VY_MAX, VY_MAX}, {-OMEGA_MAX, OMEGA_MAX},
                        {0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0},
                    }};
                    const std::vector<std::pair<double,double>> limits(
                        OBS_LIMITS.begin(), OBS_LIMITS.begin() + obs_vals.size());
                    enc_currents = rl_enc.encodeObservationLarge(obs_vals, limits);
                }
                for (size_t i = 0; i < enc_currents.size() && i + 1 < static_cast<size_t>(n_channels); ++i)
                    currents[i + 1] = enc_currents[i];
            } else {
                if (nInput_ >= 1) currents[1] = (rlt::get(obs_mat, 0, 0) + BOUND) / (2.0 * BOUND) * 20.0;
                if (nInput_ >= 2) currents[2] = (rlt::get(obs_mat, 0, 1) + BOUND) / (2.0 * BOUND) * 20.0;
                if (nInput_ >= 3) currents[3] = (rlt::get(obs_mat, 0, 2) + M_PI) / (2.0 * M_PI) * 20.0;
                if (nInput_ >= 4) currents[4] = (rlt::get(obs_mat, 0, 3) + VX_MAX) / (2.0 * VX_MAX) * 20.0;
                if (nInput_ >= 5) currents[5] = (rlt::get(obs_mat, 0, 4) + VY_MAX) / (2.0 * VY_MAX) * 20.0;
                if (nInput_ >= 6) currents[6] = (rlt::get(obs_mat, 0, 5) + OMEGA_MAX) / (2.0 * OMEGA_MAX) * 20.0;
                if (nInput_ >= 7) currents[7] = rlt::get(obs_mat, 0, 6) * 20.0;
                if (nInput_ >= 8) currents[8] = rlt::get(obs_mat, 0, 7) * 20.0;
                if (nInput_ >= 9) currents[9] = rlt::get(obs_mat, 0, 8) * 20.0;
            }
            sr.currents = std::move(currents);
        }

        sr.out    = ft::runWindow(net, sr, window_steps, outputsRead(task));
        sr.action = decodeStep(task, sr.out);

        rlt::set(action_mat, 0, 0, sr.action[0]);
        rlt::set(action_mat, 0, 1, sr.action[1]);
        rlt::step(device, env, params, state, action_mat, next_state, rng);
        total_reward += rlt::reward(device, env, params, state, action_mat, next_state, rng);
        state = next_state;
        rec.steps.push_back(std::move(sr));

        if (rlt::terminated(device, env, params, state, rng)) break;
    }
    rec.shaped = rec.orig = total_reward;
    return rec;
}

}  // namespace ftrec
}  // namespace wann
