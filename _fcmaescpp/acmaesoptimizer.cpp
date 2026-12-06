// Copyright (c) Dietmar Wolz.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory.

// Eigen based implementation of active CMA-ES

// Supports parallel fitness function evaluation.
//
// For expensive objective functions (e.g. machine learning parameter optimization) use the workers
// parameter to parallelize objective function evaluation. The workers parameter should be limited
// the population size because otherwize poulation update is delayed.

// Derived from http://cma.gforge.inria.fr/cmaes.m which follows
// https://www.researchgate.net/publication/227050324_The_CMA_Evolution_Strategy_A_Comparing_Review

// Requires Eigen version >= 3.4 because new slicing capabilities are used, see
// https://eigen.tuxfamily.org/dox-devel/group__TutorialSlicingIndexing.html
// requires https://github.com/bab2min/EigenRand for random number generation.

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <random>
#include <float.h>
#include <stdint.h>
#include <ctime>
#include "acmaesoptimizer.hpp"
#include "hansen_reference.hpp"
#include "evaluator.h"

using namespace std;

namespace acmaes {

static ivec inverse(const ivec &indices) {
    ivec inverse = ivec(indices.size());
    for (int i = 0; i < indices.size(); i++)
        inverse(indices(i)) = i;
    return inverse;
}

static vec sequence(double start, double end, double step) {
    int size = (int) ((end - start) / step + 1);
    vec d(size);
    double value = start;
    for (int r = 0; r < size; r++) {
        d(r) = value;
        value += step;
    }
    return d;
}

class AcmaesOptimizer {

public:

    AcmaesOptimizer(long runid_, Fitness *fitfun_, int popsize_, int mu_,
            const vec &guess_, const vec &inputSigma_, int maxEvaluations_,
            double accuracy_, double stopfitness_, double stopTolHistFun_,
            int update_gap_, long seed, bool repair_z_ = false) {
        // runid used for debugging / logging
        runid = runid_;
        // fitness function to minimize
        fitfun = fitfun_;
        // initial guess for the arguments of the fitness function
        guess = guess_;
        // accuracy = 1.0 is default, > 1.0 reduces accuracy
        accuracy = accuracy_;
        // number of objective variables/problem dimension
        dim = guess_.size();
        // population size, offspring number. The primary strategy parameter to play
        // with, which can be increased from its default value. Increasing the
        // population size improves global search properties in exchange to speed.
        // Speed decreases, as a rule, at most linearly with increasing population
        // size. It is advisable to begin with the default small population size.
        if (popsize_ > 0)
            popsize = popsize_;
        else
            popsize = 4 + int(3. * log(dim));
        // individual sigma values - initial search volume. inputSigma determines
        // the initial coordinate wise standard deviations for the search. Setting
        // SIGMA one third of the initial search region is appropriate.
        if (inputSigma_.size() == 1)
            inputSigma = vec::Constant(dim, inputSigma_[0]);
        else
            inputSigma = inputSigma_;
        // overall standard deviation - search volume.
        sigma = inputSigma.maxCoeff();
        // termination criteria
        // maximal number of evaluations allowed.
        maxEvaluations = maxEvaluations_;
        // limit for fitness value.
        stopfitness = stopfitness_;
        // stop if x-changes larger stopTolUpX.
        stopTolUpX = 1e3 * sigma;
        // stop if x-change smaller stopTolX.
        stopTolX = 1e-11 * sigma * accuracy;
        // stop if fun-changes smaller stopTolFun.
        stopTolFun = 1e-12 * accuracy;
        // stop if back fun-changes smaller stopTolHistFun.
        stopTolHistFun = stopTolHistFun_ < 0 ? 1e-13 * accuracy : stopTolHistFun_;
        // selection strategy parameters
        // number of parents/points for recombination.
        mu = mu_ > 0 ? mu_ : popsize / 2;
        // array for weighted recombination.
        weights = (log(sequence(1, mu, 1).array()) * -1.) + log(mu + 0.5);
        double sumw = weights.sum();
        double sumwq = weights.squaredNorm();
        weights *= 1. / sumw;
        // variance-effectiveness of sum w_i x_i.
        mueff = sumw * sumw / sumwq;

        // dynamic strategy parameters and constants
        // cumulation constant.
        cc = (4. + mueff / dim) / (dim + 4. + 2. * mueff / dim);
        // cumulation constant for step-size.
        cs = (mueff + 2.) / (dim + mueff + 3.);
        // damping for step-size.
        damps = (1. + 2. * std::max(0., sqrt((mueff - 1.) / (dim + 1.)) - 1.))
                * max(0.3,
                        1. - // modification for short runs
                                dim / (1e-6 + (maxEvaluations/popsize)))
                + cs; // minor increment
        // learning rate for rank-one update.
        ccov1 = 2. / ((dim + 1.3) * (dim + 1.3) + mueff);
        // learning rate for rank-mu update'
        ccovmu = min(1. - ccov1,
                2. * (mueff - 2. + 1. / mueff)
                        / ((dim + 2.) * (dim + 2.) + mueff));
        // expectation of ||N(0,I)|| == norm(randn(N,1)).
        chiN = sqrt(dim) * (1. - 1. / (4. * dim) + 1 / (21. * dim * dim));
        ccov1Sep = min(1., ccov1 * (dim + 1.5) / 3.);
        ccovmuSep = min(1. - ccov1, ccovmu * (dim + 1.5) / 3.);
        // REPAIR-Z: option repair_z (default false, the update of 2.1.0 and
        // earlier). true recomputes the z of samples repaired onto the
        // bounds, see repairArz().
        repair_z = repair_z_;
        // lazy covariance update gap
        lazy_update_gap =
                update_gap_ >= 0 ?
                        update_gap_ :
                        1.0 / (ccov1 + ccovmu + 1e-23) / dim / 10.0;
        // CMA internal values - updated each generation
        // objective variables.
        xmean = fitfun->encode(guess);
        // evolution path.
        pc = zeros(dim);
        // evolution path for sigma.
        ps = zeros(dim);
        // norm of ps, stored for efficiency.
        normps = ps.norm();
        // coordinate system.
        B = Eigen::MatrixXd::Identity(dim, dim);
        // diagonal of sqrt(D), stored for efficiency.
        diagD = inputSigma / sigma;
        diagC = diagD.cwiseProduct(diagD);
        // B*D, stored for efficiency.
        BD = B.cwiseProduct(diagD.transpose().replicate(dim, 1));
        // covariance matrix.
        C = B * (Eigen::MatrixXd::Identity(dim, dim) * B.transpose());
        // number of iterations.
        iterations = 1;
        // size of history queue of best values.
        historySize = 10 + int(3. * 10. * dim / popsize);
        // stop criteria
        stop = 0;
        // best value so far
        bestValue = DBL_MAX;
        // best parameters so far
        bestX = guess;
        // history queue of best values.
        fitnessHistory = vec::Constant(historySize, DBL_MAX);
        fitnessHistory(0) = bestValue;
        rs = new pcg64(seed);

        computeArz = true;
        repaired = std::vector<bool>(popsize, false);
        fitness = vec(popsize);
        arx = mat(dim, popsize);
    }

    ~AcmaesOptimizer() {
        delete rs;
    }

    // param zmean weighted row matrix of the gaussian random numbers generating the current offspring
    // param xold xmean matrix of the previous generation
    // return hsig flag indicating a small correction

    bool updateEvolutionPaths(const vec &zmean, const vec &xold) {
        ps = ps * (1. - cs) + ((B * zmean) * sqrt(cs * (2. - cs) * mueff));
        normps = ps.norm();
        bool hsig = normps / sqrt(1. - pow(1. - cs, 2. * iterations)) / chiN
                < 1.4 + 2. / (dim + 1.);
        pc *= (1. - cc);
        if (hsig)
            pc += (xmean - xold) * (sqrt(cc * (2. - cc) * mueff) / sigma);
        return hsig;
    }

    // param hsig flag indicating a small correction
    // param bestArx fitness-sorted matrix of the argument vectors producing the current offspring
    // param arz unsorted matrix containing the gaussian random values of the current offspring
    // param arindex indices indicating the fitness-order of the current offspring
    // param xold xmean matrix of the previous generation

    double updateCovariance(bool hsig, const mat &bestArx, const mat &arz,
            const ivec &arindex, const mat &xold) {
        double negccov = 0;
        if (ccov1 + ccovmu > 0) {
            mat arpos = (bestArx - xold.replicate(1, mu)) * (1. / sigmaOld); // mu difference vectors
            mat roneu = pc * pc.transpose() * ccov1;
            // minor correction if hsig==false
            double oldFac = hsig ? 0 : ccov1 * cc * (2. - cc);
            oldFac += 1. - ccov1 - ccovmu;
            // Adapt covariance matrix C active CMA
            negccov = (1. - ccovmu) * 0.25 * mueff
                    / (pow(dim + 2., 1.5) + 2. * mueff);
            double negminresidualvariance = 0.66;
            // keep at least 0.66 in all directions, small popsize are most critical
            double negalphaold = 0.5; // where to make up for the variance loss,
            // prepare vectors, compute negative updating matrix Cneg
            ivec arReverseIndex = arindex.reverse();
            mat arzneg = arz(Eigen::indexing::all, arReverseIndex.head(mu));
            vec arnorms = arzneg.colwise().norm();
            // The negative update rescales the worst samples by ratios of
            // their z norms, dividing by the smallest. A zero norm (a sample
            // told at exactly the mean, e.g. one clipped onto a mean that
            // lies on a bound, whose z is recomputed from its point) gives
            // 0 * inf = NaN in Cneg, and a non-finite norm does the same;
            // NaN in C ends the run (stop 2). In that generation the
            // negative part is skipped: no Cneg, negccov = 0, so C gets the
            // positive (rank-one and rank-mu) update only. With all norms
            // finite and nonzero the code below runs unchanged.
            if (!(arnorms.array() > 0.).all() || !arnorms.allFinite()) {
                C = (C * oldFac) + roneu
                        + (arpos * ccovmu
                                * weights.replicate(1, dim).cwiseProduct(
                                        arpos.transpose()));
                return 0.;
            }
            ivec idxnorms = sort_index(arnorms);
            vec arnormsSorted = arnorms(idxnorms);
            ivec idxReverse = idxnorms.reverse();
            vec arnormsReverse = arnorms(idxReverse);
            arnorms = arnormsReverse.cwiseQuotient(arnormsSorted);
            vec arnormsInv = arnorms(inverse(idxnorms));
            mat sqarnw = arnormsInv.cwiseProduct(arnormsInv).transpose()
                    * weights;
            double negcovMax = (1. - negminresidualvariance) / sqarnw(0);
            if (negccov > negcovMax)
                negccov = negcovMax;
            arzneg = arzneg.cwiseProduct(
                    arnormsInv.transpose().replicate(dim, 1));
            mat artmp = BD * arzneg;
            mat Cneg = artmp * weights.asDiagonal() * artmp.transpose();
            oldFac += negalphaold * negccov;
            C = (C * oldFac) + roneu
                    + (arpos * (ccovmu + (1. - negalphaold) * negccov)
                            * weights.replicate(1, dim).cwiseProduct(
                                    arpos.transpose())) - (Cneg * negccov);
        }
        return negccov;
    }

    // Update B and diagD from C
    // param negccov Negative covariance factor.

    void updateBD(double negccov) {

        if (ccov1 + ccovmu + negccov > 0
                && (std::fmod(iterations,
                        1. / (ccov1 + ccovmu + negccov) / dim / 10.)) < 1.) {
            // to achieve O(N^2) enforce symmetry to prevent complex numbers
            for (int j = 0; j < dim; ++j)
                C.col(j).tail(dim-j-1) = C.row(j).tail(dim-j-1).transpose();
            Eigen::SelfAdjointEigenSolver<mat> sades;
            sades.compute(C);
            // diagD defines the scaling
            diagD = sades.eigenvalues();
            B = sades.eigenvectors();
            if (diagD.minCoeff() <= 0) {
                for (int i = 0; i < dim; i++)
                    if (diagD(i, 0) < 0)
                        diagD(i, 0) = 0.;
                double tfac = diagD.maxCoeff() / 1e14;
                C += Eigen::MatrixXd::Identity(dim, dim) * tfac;
                diagD += vec::Constant(dim, 1.0) * tfac;
            }
            if (diagD.maxCoeff() > 1e14 * diagD.minCoeff()) {
                double tfac = diagD.maxCoeff() / 1e14 - diagD.minCoeff();
                C += Eigen::MatrixXd::Identity(dim, dim) * tfac;
                diagD += vec::Constant(dim, 1.0) * tfac;
            }
            diagC = C.diagonal();
            diagD = diagD.cwiseSqrt(); // D contains standard deviations now
            BD = B.cwiseProduct(diagD.transpose().replicate(dim, 1));
        }
    }

    mat ask_all() { // undecoded
        // generate popsize offspring.
        arz = normal(dim, popsize, *rs, gauss_01);
        mat xs(dim, popsize);
        for (int k = 0; k < popsize; k++) {
            vec delta = (BD * arz.col(k)) * sigma;
            vec x = xmean + delta;
            xs.col(k) = fitfun->getClosestFeasibleNormed(x);
            repaired[k] = xs.col(k) != x;
        }
        computeArz = false;
        return xs;
    }

    int tell_all(const vec &ys, const mat &xs) {
       told = 0;
       // The update takes the z of the supplied points. Set before the tells:
       // ask_all() clears it, and the last tell performs the update.
       computeArz = true;
       for (int p = 0; p < popsize; p++)
           tell(ys(p), xs.col(p));
       return stop;
    }

    int tell_all_asked(const vec &ys, const mat &xs) {
       told = 0;
       for (int p = 0; p < popsize; p++)
           tell(ys(p), xs.col(p));
       computeArz = false;
       return stop;
    }

    mat getPopulation() const {
        mat pop(dim, popsize);
        for (int p = 0; p < popsize; p++)
            pop.col(p) = fitfun->decode(fitfun->getClosestFeasibleNormed(popX.col(p)));
        return pop;
    }

    vec ask() {
        // ask for one new argument vector.
        vec arz1 = normalVec(dim, *rs, gauss_01);
        vec delta = (BD * arz1) * sigma;
        vec arx1 = fitfun->getClosestFeasibleNormed(xmean + delta);
        computeArz = true;
        return arx1;
    }

    int tell(double y, const vec &x) {
        //tell function value for a argument list retrieved by ask_one().
        fitness[told] = isfinite(y) ? y : DBL_MAX;
        arx.col(told) = x;
        told++;
        if (told >= popsize) {
            xmean = fitfun->getClosestFeasibleNormed(xmean);
            if (computeArz) {
                try {
                    if ((diagD.array() > 0.).all() && diagD.allFinite()) {
                        arz.noalias() = B.transpose() * ((arx.colwise() - xmean) / sigma);
                        arz.array().colwise() /= diagD.col(0).array();
                    } else {
                        arz = BD.inverse() * ((arx.colwise() - xmean) / sigma);
                    }
                } catch (std::exception &e) {
                    arz = normal(dim, popsize, *rs, gauss_01);
                }
            } else if (repair_z)
                // REPAIR-Z: the one call that enables the repaired-sample
                // update, guarded by the option repair_z (default false).
                // With repair_z == false the update is that of 2.1.0 and
                // earlier (z of the unrepaired samples).
                repairArz();
            updateCMA();
            told = 0;
            iterations += 1;
        }
        return stop;
    }

    // Samples moved into the bounds by ask_all() are told at their repaired
    // point, so their z is recomputed as D^-1 B^T (x - xmean) / sigma.
    // Otherwise the mean follows the repaired points while the evolution
    // paths and the rank-mu / active update follow the unrepaired samples;
    // on problems whose samples keep hitting the bounds the step size then
    // grows until the run stops (stopTolUpX). Unrepaired samples keep their z.
    //
    // REPAIR-Z: this changes results on every problem whose samples reach
    // the bounds, including advanced retry, which narrows the bounds around
    // good solutions. It has one call site, in tell(), and is the option
    // repair_z (default false, which skips it); see CHANGELOG.md.
    void repairArz() {
        for (int k = 0; k < popsize; k++) {
            if (!repaired[k])
                continue;
            vec y = (arx.col(k) - xmean) / sigma;
            arz.col(k) = (B.transpose() * y).cwiseQuotient(diagD);
            repaired[k] = false;
        }
    }

    void updateCMA() {
        // sort by fitness and compute weighted mean into xmean
        ivec arindex = sort_index(fitness);
        // calculate new xmean, this is selection and recombination
        vec xold = xmean; // for speed up of Eq. (2) and (3)
        ivec bestIndex = arindex.head(mu);
        mat bestArx = arx(Eigen::indexing::all, bestIndex);
        xmean = bestArx * weights;
        mat bestArz = arz(Eigen::indexing::all, bestIndex);
        mat zmean = bestArz * weights;
        bool hsig = updateEvolutionPaths(zmean, xold);
        // adapt step size sigma
        sigmaOld = sigma;
        sigma *= exp(min(1.0, (normps / chiN - 1.) * cs / damps));
        double bestFitness = fitness(arindex(0));
        double worstFitness = fitness(arindex(arindex.size() - 1));
        if (bestValue > bestFitness) {
            bestValue = bestFitness;
            bestX = fitfun->decode(bestArx.col(0));
            if (isfinite(stopfitness) && bestFitness < stopfitness) {
                stop = 1;
                return;
            }
        }
        if (iterations >= last_update + lazy_update_gap) {
            last_update = iterations;
            double negccov = updateCovariance(hsig, bestArx, arz, arindex,
                    xold);
            updateBD(negccov);
            // handle termination criteria
            vec sqrtDiagC = diagC.cwiseSqrt();
            vec pcCol = pc;
            for (int i = 0; i < dim; i++) {
                if (sigma * (max(abs(pcCol[i]), sqrtDiagC[i])) > stopTolX)
                    break;
                if (i >= dim - 1)
                    stop = 2;
            }
            if (stop > 0)
                return;
            for (int i = 0; i < dim; i++)
                if (sigma * sqrtDiagC[i] > stopTolUpX)
                    stop = 3;
            if (stop > 0)
                return;
        }
        double historyBest = fitnessHistory.minCoeff();
        double historyWorst = fitnessHistory.maxCoeff();
        if (iterations > 2
                && max(historyWorst, worstFitness)
                        - min(historyBest, bestFitness) < stopTolFun) {
            stop = 4;
            return;
        }
        if (iterations > fitnessHistory.size()
                && historyWorst - historyBest < stopTolHistFun) {
            stop = 5;
            return;
        }
        // condition number of the covariance matrix exceeds 1e14
        if (diagD.maxCoeff() / diagD.minCoeff() > 1e7 * 1.0 / sqrt(accuracy)) {
            stop = 6;
            return;
        }
        // adjust step size in case of equal function values (flat fitness)
        if (bestValue == fitness[arindex[(int) (0.1 + popsize / 4.)]]) {
            sigma *= exp(0.2 + cs / damps);
        }
        if (iterations > 2
                && max(historyWorst, bestFitness)
                        - std::min(historyBest, bestFitness) == 0) {
            sigma *= ::exp(0.2 + cs / damps);
        }
        // store best in history
        for (Eigen::Index i = fitnessHistory.size() - 1; i > 0; --i)
            fitnessHistory[i] = fitnessHistory[i - 1];
        fitnessHistory[0] = bestFitness;
    }

    int doOptimize() {

        // -------------------- Generation Loop --------------------------------
        iterations = 0;
        fitfun->resetEvaluations();
        while (fitfun->evaluations() < maxEvaluations && !fitfun->terminate()) {
            // generate and evaluate popsize offspring
            mat xs = ask_all();
            vec ys(popsize);
            fitfun->values(xs, ys); // decodes
            told = 0;
            for (int k = 0; k < popsize && stop == 0; k++)
                tell(ys(k), xs.col(k)); // tell encoded
            if (stop != 0)
                return fitfun->evaluations();
        }
        return fitfun->evaluations();
    }

    int do_optimize_delayed_update(int workers) {
        iterations = 0;
        fitfun->resetEvaluations();
        const int window = std::min(workers, maxEvaluations);
        ScalarEvaluator evaluator(*fitfun, window);
        int submitted = window;
        int pending = window;
        for (int id = 0; id < window; ++id)
            evaluator.submit(id, ask()); // The worker decodes exactly once.

        double best_completed = bestValue;
        vec best_completed_x;
        while (pending > 0) {
            const int id = evaluator.take();
            const auto &finished = evaluator.slot(id);
            --pending;
            if (finished.evaluated) {
                if (isfinite(finished.y) && finished.y < best_completed) {
                    best_completed = finished.y;
                    best_completed_x = finished.x;
                }
                if (stop == 0)
                    tell(finished.y, finished.x);
                if (isfinite(stopfitness) && best_completed < stopfitness)
                    stop = 1;
            }
            if (stop == 0 && submitted < maxEvaluations && !fitfun->terminate()) {
                evaluator.submit(id, ask());
                ++pending;
                ++submitted;
            }
        }
        if (best_completed < bestValue) {
            bestValue = best_completed;
            bestX = fitfun->decode(best_completed_x);
        }
        return fitfun->evaluations();
    }

    vec getBestX() const {
        return bestX;
    }

    double getBestValue() const {
        return bestValue;
    }

    double getIterations() const {
        return iterations;
    }

    int getStop() const {
        return stop;
    }

    Fitness* getFitfun() const {
        return fitfun;
    }

    int getDim() const {
        return dim;
    }

    int getPopsize() const {
        return popsize;
    }

    Fitness* getFitfunPar() const {
        return fitfun;
    }

    mat popX;

private:
    long runid;
    Fitness *fitfun;
    vec guess;
    double accuracy;
    int popsize; // population size
    vec inputSigma;
    int dim;
    int maxEvaluations;
    double stopfitness;
    double stopTolUpX;
    double stopTolX;
    double stopTolFun;
    double stopTolHistFun;
    int mu; //
    vec weights;
    double mueff; //
    double sigma;
    double cc;
    double cs;
    double damps;
    double ccov1;
    double ccovmu;
    double chiN;
    double ccov1Sep;
    double ccovmuSep;
    double lazy_update_gap = 0;
    double sigmaOld = 1;
    vec xmean;
    vec pc;
    vec ps;
    double normps;
    mat B;
    mat BD;
    mat diagD;
    mat C;
    vec diagC;
    mat arz;
    mat arx;
    vec fitness;
    int iterations = 0;
    int last_update = 0;
    vec fitnessHistory;
    int historySize;
    double bestValue;
    vec bestX;
    int stop;
    int told = 0;
    pcg64 *rs;
    // normal distribution of this instance (keeps its own cached value)
    std::normal_distribution<> gauss_01;
    bool computeArz;
    // REPAIR-Z option: call repairArz() in tell() after ask_all()
    bool repair_z = false;
    // columns of the last ask_all() population moved into the bounds
    std::vector<bool> repaired;
};
}

namespace acmaes {

namespace {

void initialize_problem(
        int dim, const double *init, const double *lower, const double *upper,
        const double *sigma, bool &normalize, vec &guess, vec &lower_limit,
        vec &upper_limit, vec &input_sigma) {
    guess.resize(dim);
    input_sigma.resize(dim);
    for (int i = 0; i < dim; i++) {
        guess[i] = init[i];
        input_sigma[i] = sigma[i];
    }
    if (lower != nullptr && upper != nullptr) {
        lower_limit.resize(dim);
        upper_limit.resize(dim);
        for (int i = 0; i < dim; i++) {
            lower_limit[i] = lower[i];
            upper_limit[i] = upper[i];
        }
    } else {
        lower_limit.resize(0);
        upper_limit.resize(0);
        normalize = false;
    }
}

mat encode_population(const Fitness &fitfun, const mat &decoded) {
    mat encoded(decoded.rows(), decoded.cols());
    for (int p = 0; p < decoded.cols(); p++)
        encoded.col(p) = fitfun.encode(decoded.col(p));
    return encoded;
}

mat decode_population(const Fitness &fitfun, const mat &encoded) {
    mat decoded(encoded.rows(), encoded.cols());
    for (int p = 0; p < encoded.cols(); p++)
        decoded.col(p) = fitfun.decode(
            fitfun.getClosestFeasibleNormed(encoded.col(p))
        );
    return decoded;
}

AcmaResult make_result(const AcmaesOptimizer &opt, const Fitness &fitfun) {
    AcmaResult result;
    result.x = opt.getBestX();
    result.y = opt.getBestValue();
    result.evaluations = fitfun.evaluations();
    result.iterations = static_cast<int>(opt.getIterations());
    result.stop = opt.getStop();
    return result;
}

}  // namespace

class AcmaState::Impl {
public:
    Impl(long runid, int dim, const double *init, const double *lower,
            const double *upper, const double *sigma, int max_evals,
            double stop_fitness, double stop_tol_hist_fun, int mu, int popsize,
            double accuracy, long seed, bool normalize,
            bool /*use_delayed_update*/, int update_gap, bool repair_z,
            bool hansen_reference) {
        if (popsize == strategy_default)
            popsize = hansen_reference ? 0 : 31;
        if (max_evals == strategy_default)
            max_evals = hansen_reference ? 0 : 100000;
        if (hansen_reference) {
            reference = std::make_unique<HansenReference>(runid, dim, init, lower, upper,
                sigma, max_evals, stop_fitness, stop_tol_hist_fun, mu, popsize,
                accuracy, seed, normalize, update_gap);
            return;
        }
        initialize_problem(dim, init, lower, upper, sigma, normalize, guess,
                           lower_limit, upper_limit, input_sigma);
        fitfun = std::make_unique<Fitness>(
            noop_callback, noop_callback_par, dim, 1, lower_limit, upper_limit
        );
        fitfun->setNormalize(normalize);
        opt = std::make_unique<AcmaesOptimizer>(
            runid, fitfun.get(), popsize, mu, guess, input_sigma, max_evals,
            accuracy, stop_fitness, stop_tol_hist_fun, update_gap, seed,
            repair_z
        );
        population_decoded = guess.replicate(1, opt->getPopsize());
        asked_x = encode_population(*fitfun, population_decoded);
    }

    mat ask() {
        if (reference)
            return reference->ask();
        asked_x = opt->ask_all();
        population_decoded = decode_population(*fitfun, asked_x);
        return population_decoded;
    }

    int tell(const vec &ys) {
        if (reference)
            return reference->tell(ys);
        opt->tell_all_asked(ys, asked_x);
        evaluations += static_cast<int>(ys.size());
        return opt->getStop();
    }

    int tell_x(const vec &ys, const mat &xs) {
        if (reference)
            return reference->tell_x(ys, xs);
        asked_x = encode_population(*fitfun, xs);
        population_decoded = xs;
        opt->tell_all(ys, asked_x);
        evaluations += static_cast<int>(ys.size());
        return opt->getStop();
    }

    mat population() const {
        return reference ? reference->population() : population_decoded;
    }

    AcmaResult result() const {
        if (reference)
            return reference->result();
        AcmaResult current = make_result(*opt, *fitfun);
        current.evaluations = evaluations;
        return current;
    }

    int dim() const {
        return reference ? reference->dim() : opt->getDim();
    }

    int popsize() const {
        return reference ? reference->popsize() : opt->getPopsize();
    }

    int stop() const {
        return reference ? reference->stop() : opt->getStop();
    }

private:
    vec guess;
    vec lower_limit;
    vec upper_limit;
    vec input_sigma;
    std::unique_ptr<Fitness> fitfun;
    std::unique_ptr<AcmaesOptimizer> opt;
    std::unique_ptr<HansenReference> reference;
    mat asked_x;
    mat population_decoded;
    int evaluations = 0;
};

AcmaResult optimize_acma(
        long runid, callback_type func, callback_parallel func_par, int dim,
        const double *init, const double *lower, const double *upper,
        const double *sigma, int max_evals, double stop_fitness,
        double stop_tol_hist_fun, int mu, int popsize, double accuracy,
        long seed, bool normalize, bool use_delayed_update, int update_gap,
        int workers, bool repair_z, bool hansen_reference) {
    if (popsize == strategy_default)
        popsize = hansen_reference ? 0 : 31;
    if (max_evals == strategy_default)
        max_evals = hansen_reference ? 0 : 100000;
    if (hansen_reference)
        return optimize_hansen_reference(runid, func, func_par, dim, init, lower, upper,
            sigma, max_evals, stop_fitness, stop_tol_hist_fun, mu, popsize,
            accuracy, seed, normalize, update_gap, workers);
    vec guess, lower_limit, upper_limit, input_sigma;
    initialize_problem(dim, init, lower, upper, sigma, normalize, guess,
                       lower_limit, upper_limit, input_sigma);

    Fitness fitfun(func, func_par, dim, 1, lower_limit, upper_limit);
    fitfun.setNormalize(normalize);

    AcmaesOptimizer opt(runid, &fitfun, popsize, mu, guess, input_sigma,
            max_evals, accuracy, stop_fitness, stop_tol_hist_fun, update_gap,
            seed, repair_z);
    int evaluations = 0;
    try {
        if (workers > 1 && use_delayed_update)
            evaluations = opt.do_optimize_delayed_update(workers);
        else
            evaluations = opt.doOptimize();
    } catch (std::exception &e) {
        cout << e.what() << endl;
        AcmaResult failure = make_result(opt, fitfun);
        failure.stop = -1;
        return failure;
    }
    AcmaResult result = make_result(opt, fitfun);
    result.evaluations = evaluations;
    return result;
}

AcmaState::AcmaState(
        long runid, int dim, const double *init, const double *lower,
        const double *upper, const double *sigma, int max_evals,
        double stop_fitness, double stop_tol_hist_fun, int mu, int popsize,
        double accuracy, long seed, bool normalize, bool use_delayed_update,
        int update_gap, bool repair_z, bool hansen_reference)
        : impl_(std::make_unique<Impl>(runid, dim, init, lower, upper, sigma,
                  max_evals, stop_fitness, stop_tol_hist_fun, mu, popsize,
                  accuracy, seed, normalize, use_delayed_update, update_gap,
                  repair_z, hansen_reference)) {
}

AcmaState::~AcmaState() = default;

mat AcmaState::ask() {
    return impl_->ask();
}

int AcmaState::tell(const vec &ys) {
    return impl_->tell(ys);
}

int AcmaState::tell_x(const vec &ys, const mat &xs) {
    return impl_->tell_x(ys, xs);
}

mat AcmaState::population() const {
    return impl_->population();
}

AcmaResult AcmaState::result() const {
    return impl_->result();
}

int AcmaState::dim() const {
    return impl_->dim();
}

int AcmaState::popsize() const {
    return impl_->popsize();
}

int AcmaState::stop() const {
    return impl_->stop();
}

}  // namespace acmaes
