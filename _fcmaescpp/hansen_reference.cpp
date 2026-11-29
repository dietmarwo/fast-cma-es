// The strategy uses Hansen's embeddable ANSI C reference; see NOTICE.cmaes.
// The smooth coordinate mapping follows the reference boundary transformation.

#include "hansen_reference.hpp"
#include "evaluator.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace acmaes {
namespace {

constexpr double worst_score = std::numeric_limits<double>::max();

// Report the first reason of the reference message, the order in which the
// Rust port tests them. Codes follow active CMA-ES: 2 marks steps too small
// to change the mean (TolX or NoEffect), 6 an ill-conditioned covariance.
int stop_code(const char *reason) {
    if (reason == nullptr)
        return 0;
    static const struct { const char *prefix; int code; } reasons[] = {
        {"Fitness:", 1},         {"TolFun:", 4},  {"TolFunHist:", 5},
        {"TolX:", 2},            {"TolUpX:", 3},  {"ConditionNumber:", 6},
        {"NoEffect", 2},
    };
    for (const auto &r : reasons)
        if (std::strncmp(reason, r.prefix, std::strlen(r.prefix)) == 0)
            return r.code;
    return 0; // A call or iteration limit is normal completion.
}

}  // namespace

double HansenReference::Axis::forward(double x) const {
    if (lower == upper)
        return lower;
    const double lo = map_lower, hi = map_upper;
    const double a = margin_lower, b = margin_upper;
    const double period = 2.0 * (hi - lo + a + b);
    const double left = lo - 2.0 * a - (hi - lo) / 2.0;
    const double right = hi + 2.0 * b + (hi - lo) / 2.0;
    if (x < left)
        x += period * (1.0 + std::trunc((left - x) / period));
    if (x > right)
        x -= period * (1.0 + std::trunc((x - right) / period));
    if (x < lo - a)
        x += 2.0 * (lo - a - x);
    if (x > hi + b)
        x -= 2.0 * (x - hi - b);
    if (x < lo + a) {
        const double d = x - (lo - a);
        x = lo + d * d / 4.0 / a;
    } else if (x > hi - b) {
        const double d = x - (hi + b);
        x = hi - d * d / 4.0 / b;
    }
    if (normalize)
        x = lower + (0.5 * (x + 1.0)) * (upper - lower);
    return std::clamp(x, lower, upper);
}

double HansenReference::Axis::inverse(double x) const {
    if (lower == upper)
        return normalize ? 0.0 : lower;
    x = std::clamp(x, lower, upper);
    if (normalize)
        x = std::clamp(2.0 * (x - (0.5 * (lower + upper))) / (upper - lower), -1.0, 1.0);
    if (x < map_lower + margin_lower)
        return map_lower - margin_lower + 2.0 * std::sqrt(margin_lower * (x - map_lower));
    if (x > map_upper - margin_upper)
        return map_upper + margin_upper - 2.0 * std::sqrt(margin_upper * (map_upper - x));
    return x;
}

bool HansenReference::Axis::contains(double x) const {
    return x >= lower && x <= upper;
}

HansenReference::HansenReference(long runid, int dim, const double *init,
                                 const double *lower, const double *upper,
                                 const double *sigma, int max_evals, double stop_fitness,
                                 double stop_hist, int mu, int popsize, double accuracy,
                                 long seed, bool normalize, int update_gap) {
    if (dim <= 0 || init == nullptr || sigma == nullptr || (lower == nullptr) != (upper == nullptr))
        throw std::invalid_argument("invalid Hansen reference CMA-ES input dimensions");
    if (!(std::isfinite(accuracy) && accuracy > 0.0) || max_evals < 0)
        throw std::invalid_argument("Hansen reference CMA-ES requires positive accuracy and a nonnegative budget");
    const int lambda = popsize < 2 ? 4 + static_cast<int>(3.0 * std::log(dim)) : popsize;
    if (mu > lambda)
        throw std::invalid_argument("Hansen reference CMA-ES requires mu <= popsize");
    vec start(dim), deviations(dim), physical(dim);
    double trace = 0;
    if (lower != nullptr)
        axes_.reserve(dim);
    for (int i = 0; i < dim; ++i) {
        if (!std::isfinite(init[i]) || !std::isfinite(sigma[i]) || sigma[i] <= 0.0)
            throw std::invalid_argument("Hansen reference CMA-ES requires a finite guess and positive sigma");
        start[i] = physical[i] = init[i];
        deviations[i] = sigma[i];
        trace += sigma[i] * sigma[i];
        if (lower != nullptr) {
            const double lo = lower[i], hi = upper[i], width = hi - lo;
            if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(width)
                || lo > hi || !std::isfinite(lo + hi))
                throw std::invalid_argument("Hansen reference CMA-ES requires a finite box");
            const double a = normalize ? -1.0 : lo, b = normalize ? 1.0 : hi;
            const double half = (b - a) / 2.0;
            axes_.push_back({lo, hi, a, b, std::min(half, (1.0 + std::abs(a)) / 20.0),
                             std::min(half, (1.0 + std::abs(b)) / 20.0), normalize});
            start[i] = axes_.back().inverse(init[i]);
            physical[i] = std::clamp(init[i], lo, hi);
        }
    }
    if (!std::isfinite(trace) || trace <= 0.0 || !std::isfinite(static_cast<double>(dim) / trace))
        throw std::invalid_argument("Hansen reference CMA-ES initial covariance is out of range");

    decoded_ = physical.replicate(1, lambda);
    scores_.resize(lambda);
    best_ = {std::move(physical), worst_score, 0, 0, 0};

    // A positive low-32-bit seed has the same stream on LP64 and LLP64.
    auto seed32 = static_cast<uint32_t>(seed) + static_cast<uint32_t>(runid);
    while (seed32 > 2000000000U)
        seed32 /= 2;
    cmaes_init_para(&state_, dim, start.data(), deviations.data(),
                    static_cast<long>(seed32), lambda, "non");
    if (mu > 0)
        state_.sp.mu = mu;
    // The reference skips a due eigendecomposition while these take more than
    // 20% of the process CPU time. That makes seeded runs depend on timing, so
    // the basis is refreshed on the generation rule alone (fraction 1), as in
    // the Rust port.
    state_.sp.updateCmode.maxtime = 1.0;
    cmaes_init_final(&state_);

    // The horizon used to derive damping stays at the reference default.
    const double horizon = max_evals > 0 ? max_evals : state_.sp.stopMaxFunEvals;
    state_.sp.stopMaxFunEvals = std::min(horizon,
        static_cast<double>(std::numeric_limits<int>::max() - lambda + 1));
    state_.sp.stStopFitness.flg = std::isfinite(stop_fitness);
    state_.sp.stStopFitness.val = stop_fitness;
    state_.sp.stopTolFun = 1e-12 * accuracy;
    state_.sp.stopTolFunHist = stop_hist < 0 ? 1e-13 * accuracy : stop_hist;
    if (update_gap >= 0)
        state_.sp.updateCmode.modulo = update_gap;
}

HansenReference::~HansenReference() {
    cmaes_exit(&state_);
}

const mat &HansenReference::ask() {
    auto samples = cmaes_SamplePopulation(&state_);
    for (int p = 0; p < popsize(); ++p)
        for (int i = 0; i < dim(); ++i)
            decoded_(i, p) = axes_.empty() ? samples[p][i] : axes_[i].forward(samples[p][i]);
    pending_ = true;
    return decoded_;
}

int HansenReference::tell(const vec &ys) {
    if (ys.size() != popsize())
        throw std::invalid_argument("ys must match the population size");
    if (!pending_)
        throw std::invalid_argument("Hansen reference tell requires a pending ask");
    for (int p = 0; p < popsize(); ++p)
        scores_[p] = std::isfinite(ys[p]) ? ys[p] : worst_score;
    cmaes_UpdateDistribution(&state_, scores_.data());
    pending_ = false;
    const int best = state_.index[0];
    if (best_.iterations == 0 || scores_[best] < best_.y) {
        best_.x = decoded_.col(best);
        best_.y = scores_[best];
    }
    best_.evaluations = static_cast<int>(state_.countevals);
    best_.iterations = static_cast<int>(state_.gen);
    const char *reason = cmaes_TestForTermination(&state_);
    finished_ = reason != nullptr;
    best_.stop = stop_code(reason);
    return best_.stop;
}

int HansenReference::tell_x(const vec &ys, const mat &xs) {
    if (ys.size() != popsize() || xs.cols() != popsize() || xs.rows() != dim())
        throw std::invalid_argument("external Hansen reference batch has the wrong shape");
    for (int p = 0; p < popsize(); ++p)
        for (int i = 0; i < dim(); ++i)
            if (!std::isfinite(xs(i, p)) || (!axes_.empty() && !axes_[i].contains(xs(i, p))))
                throw std::invalid_argument("external Hansen reference candidates must be finite and feasible");
    if (!pending_) {
        if (!state_.flgEigensysIsUptodate)
            cmaes_UpdateEigensystem(&state_, 0);
        ++state_.gen;
        state_.state = 1;
    }
    for (int p = 0; p < popsize(); ++p)
        for (int i = 0; i < dim(); ++i)
            if (!pending_ || xs(i, p) != decoded_(i, p))
                state_.rgrgx[p][i] = axes_.empty() ? xs(i, p) : axes_[i].inverse(xs(i, p));
    decoded_ = xs;
    pending_ = true;
    return tell(ys);
}

AcmaResult optimize_hansen_reference(
        long runid, callback_type func, callback_parallel func_par, int dim,
        const double *init, const double *lower, const double *upper,
        const double *sigma, int max_evals, double stop_fitness, double stop_hist,
        int mu, int popsize, double accuracy, long seed, bool normalize,
        int update_gap, int workers) {
    if (func == nullptr && func_par == nullptr)
        throw std::invalid_argument("Hansen reference CMA-ES needs an objective");
    HansenReference state(runid, dim, init, lower, upper, sigma, max_evals, stop_fitness,
                          stop_hist, mu, popsize, accuracy, seed, normalize, update_gap);
    Fitness fitness(func, func_par, dim, 1, vec(), vec());
    const int lambda = state.popsize();
    const int width = std::min(workers, lambda);
    std::unique_ptr<ScalarEvaluator> evaluator;
    if (func_par == nullptr && width > 1)
        evaluator = std::make_unique<ScalarEvaluator>(fitness, width);
    vec ys(lambda);
    auto result = state.result();
    while (!state.finished() && !fitness.terminate()) {
        const mat &xs = state.ask();
        const auto before = fitness.evaluations();
        ys.setConstant(worst_score);
        if (func_par != nullptr) {
            fitness.values(xs, ys);
        } else if (evaluator) {
            for (int start = 0; start < lambda && !fitness.terminate(); start += width) {
                const int count = std::min(width, lambda - start);
                for (int i = 0; i < count; ++i)
                    evaluator->submit(i, xs.col(start + i));
                for (int i = 0; i < count; ++i) {
                    const int slot = evaluator->take();
                    const auto &done = evaluator->slot(slot);
                    if (done.evaluated && std::isfinite(done.y))
                        ys[start + slot] = done.y;
                }
            }
        } else {
            for (int p = 0; p < lambda && !fitness.terminate(); ++p) {
                double y;
                if (fitness.evaluateScalar(xs.col(p).data(), y) && std::isfinite(y))
                    ys[p] = y;
            }
        }
        if (fitness.evaluations() - before == lambda) {
            state.tell(ys);
            result = state.result();
        } else {
            Eigen::Index i;
            const double best = ys.minCoeff(&i);
            if (best < result.y) {
                result.x = xs.col(i);
                result.y = best;
            }
        }
    }
    result.evaluations = static_cast<int>(fitness.evaluations());
    return result;
}

}  // namespace acmaes
