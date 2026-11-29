#pragma once

#include "acmaesoptimizer.hpp"
#include "vendor/hansen/cmaes_interface.h"

#include <vector>

namespace acmaes {

class HansenReference {
public:
    HansenReference(long runid, int dim, const double *init, const double *lower,
                    const double *upper, const double *sigma, int max_evals,
                    double stop_fitness, double stop_hist, int mu, int popsize,
                    double accuracy, long seed, bool normalize, int update_gap);
    ~HansenReference();

    HansenReference(const HansenReference &) = delete;
    HansenReference &operator=(const HansenReference &) = delete;

    const mat &ask();
    int tell(const vec &ys);
    int tell_x(const vec &ys, const mat &xs);
    const mat &population() const { return decoded_; }
    AcmaResult result() const { return best_; }
    int dim() const { return state_.sp.N; }
    int popsize() const { return state_.sp.lambda; }
    int stop() const { return best_.stop; }
    bool finished() const { return finished_; }

private:
    struct Axis {
        double lower;
        double upper;
        double map_lower;
        double map_upper;
        double margin_lower;
        double margin_upper;
        bool normalize;

        double forward(double x) const;
        double inverse(double x) const;
        bool contains(double x) const;
    };

    cmaes_t state_{};
    std::vector<Axis> axes_;
    mat decoded_;
    vec scores_;
    AcmaResult best_;
    bool pending_ = false;
    bool finished_ = false;
};

AcmaResult optimize_hansen_reference(
    long runid, callback_type func, callback_parallel func_par, int dim,
    const double *init, const double *lower, const double *upper,
    const double *sigma, int max_evals, double stop_fitness, double stop_hist,
    int mu, int popsize, double accuracy, long seed, bool normalize,
    int update_gap, int workers);

}  // namespace acmaes
