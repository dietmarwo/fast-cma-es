// The vendored c-cmaes engine and its wrapper under the native test flags
// (ASan and UBSan in CI): seeded repeats across threads, the stop codes,
// errors as exceptions and no files in the working directory.
#include "hansen_reference.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using acmaes::HansenReference;
using acmaes::mat;
using acmaes::vec;

static void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Outcome {
    vec x;
    double y = 0;
    int evaluations = 0;
    int stop = -1;
    std::vector<double> best;
};

template <class Objective>
static Outcome run(Objective objective, int dim, double x0, double sigma, bool bounded,
                   long seed, int max_evals) {
    const vec start = vec::Constant(dim, x0), deviation = vec::Constant(dim, sigma);
    const vec lower = vec::Constant(dim, -5.0), upper = vec::Constant(dim, 5.0);
    HansenReference state(0, dim, start.data(), bounded ? lower.data() : nullptr,
                          bounded ? upper.data() : nullptr, deviation.data(), max_evals,
                          -std::numeric_limits<double>::infinity(), -1.0, 0, 0, 1.0, seed,
                          true, -1);
    Outcome outcome;
    vec ys(state.popsize());
    while (!state.finished()) {
        const mat &xs = state.ask();
        for (int p = 0; p < state.popsize(); ++p) {
            if (bounded)
                require((xs.col(p).array() >= -5.0).all() && (xs.col(p).array() <= 5.0).all(),
                        "decoded candidate outside the box");
            ys[p] = objective(xs.col(p));
        }
        outcome.best.push_back(ys.minCoeff());
        state.tell(ys);
    }
    const auto result = state.result();
    outcome.x = result.x;
    outcome.y = result.y;
    outcome.evaluations = result.evaluations;
    outcome.stop = result.stop;
    return outcome;
}

static bool same(const Outcome &a, const Outcome &b) {
    return a.x == b.x && a.y == b.y && a.evaluations == b.evaluations && a.stop == b.stop &&
           a.best == b.best;
}

static double ellipsoid(const vec &x) {
    double sum = 0;
    for (int i = 0; i < x.size(); ++i)
        sum += std::pow(1e6, i / (x.size() - 1.0)) * x[i] * x[i];
    return sum;
}

int main() {
    namespace fs = std::filesystem;
    const fs::path directory = fs::temp_directory_path() / "fcmaes-hansen-native-test";
    try {
        fs::remove_all(directory);
        fs::create_directories(directory);
        fs::current_path(directory);

        // A cheap objective: the reference CPU-time gate on eigendecompositions
        // would make these runs differ; the generation rule alone repeats.
        const Outcome first = run(ellipsoid, 10, 0.5, 0.3, true, 5, 20000);
        require(first.best.size() > 200, "run length");
        std::vector<Outcome> parallel(4);
        std::vector<std::thread> threads;
        for (auto &slot : parallel)
            threads.emplace_back([&slot] { slot = run(ellipsoid, 10, 0.5, 0.3, true, 5, 20000); });
        for (auto &thread : threads)
            thread.join();
        for (const auto &other : parallel)
            require(same(first, other), "a seeded run did not repeat");

        // Stop codes of active CMA-ES, in the reference's reporting order.
        const auto linear = [](const vec &x) { return x.sum(); };
        require(run(linear, 5, 0.5, 1e-3, false, 11, 0).stop == 3, "TolUpX code");
        const auto ill = [](const vec &x) {
            double sum = 0;
            for (int i = 0; i < x.size(); ++i)
                sum += std::pow(1e14, i / 4.0) * x[i] * x[i];
            return sum;
        };
        require(run(ill, 5, 0.5, 0.3, false, 11, 0).stop == 6, "condition code");
        const auto far = [](const vec &x) { return 1e30 * (x.array() - 1e6).square().sum(); };
        require(run(far, 5, 1e6 + 1, 0.3, false, 11, 0).stop == 2, "NoEffect code");

        // Invalid input and reference errors raise instead of exiting.
        const vec x3 = vec::Constant(3, 0.1), s3 = vec::Constant(3, 0.2);
        bool rejected = false;
        try {
            HansenReference(0, 3, x3.data(), nullptr, nullptr, s3.data(), 0, 0.0, -1.0,
                            8, 7, 1.0, 1, true, -1);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "mu > popsize accepted");
        cmaes_t raw{};
        vec start = x3, deviation = s3;
        cmaes_init_para(&raw, 3, start.data(), deviation.data(), 1, 0, "non");
        cmaes_init_final(&raw);
        bool raised = false;
        try {
            cmaes_ReSampleSingle(&raw, -1);
        } catch (const std::runtime_error &) {
            raised = true;
        }
        cmaes_exit(&raw);
        require(raised, "a reference error did not raise");

        require(fs::is_empty(directory), "the engine wrote files");
        fs::current_path(fs::temp_directory_path());
        fs::remove_all(directory);
        std::cout << "hansen reference: " << first.best.size() << " generations repeat on 5 runs\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
