#include "acmaesoptimizer.hpp"
#include "case4.hpp"

#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    try {
        using namespace acmaes;
        bool hansen_reference = false;
        int budget = 4960;
        long seed = 37;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--hansen-reference")
                hansen_reference = true;
            else if (arg == "--budget" && i + 1 < argc)
                budget = std::stoi(argv[++i]);
            else if (arg == "--seed" && i + 1 < argc)
                seed = std::stol(argv[++i]);
            else
                throw std::invalid_argument("usage: fcmaes_wind_farm [--hansen-reference] [--budget N] [--seed N]");
        }
        if (budget < 31)
            throw std::invalid_argument("budget must be at least 31");

        const int dim = case4::dimension;
        vec start(dim);
        wind_farm_start(start.data());
        const auto lower = vec::Constant(dim, -1.0).eval();
        const auto upper = vec::Constant(dim, 1.0).eval();
        const auto sigma = vec::Constant(dim, 0.025).eval();
        AcmaState solver(0, dim, start.data(), lower.data(), upper.data(), sigma.data(),
            budget, -std::numeric_limits<double>::infinity(), -1.0, 0, strategy_default,
            1.0, seed, true, false, -1, false, hansen_reference);

        vec best_x = start;
        const double baseline = wind_farm_score(start.data());
        double best_y = baseline;
        int calls = 0;
        vec scores(solver.popsize());
        while (calls + solver.popsize() <= budget) {
            const auto candidates = solver.ask();
            for (int p = 0; p < solver.popsize(); ++p) {
                scores[p] = wind_farm_score(candidates.col(p).data());
                if (scores[p] < best_y) {
                    best_y = scores[p];
                    best_x = candidates.col(p);
                }
            }
            calls += solver.popsize();
            if (solver.tell(scores) != 0)
                break;
        }

        vec physical(dim);
        double spacing, outside;
        const double aep = wind_farm_validate(best_x.data(), physical.data(), &spacing, &outside);
        if (spacing < case4::minimum_spacing - case4::spacing_tolerance ||
            outside > case4::spacing_tolerance || std::abs(aep + best_y) > 1e-8)
            throw std::runtime_error("the winning layout failed validation");
        std::cout << std::boolalpha << std::setprecision(12)
                  << "{\"hansen_reference\":" << hansen_reference
                  << ",\"population\":" << solver.popsize()
                  << ",\"evaluations\":" << calls << ",\"baseline_aep_gwh\":" << -baseline
                  << ",\"aep_gwh\":" << aep << ",\"min_spacing_m\":" << spacing
                  << ",\"max_outside_m\":" << outside << "}\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
