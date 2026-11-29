// Numeric reimplementation of the published IEA37 Case 4 wake and power model.
#include "data/wind_data.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int turbines = 81;
constexpr int directions = 360;
constexpr int speeds = 20;
constexpr double diameter = 198.0;
constexpr double k = 0.0324555;
constexpr double ct = 8.0 / 9.0;
constexpr double sigma0 = diameter / 1.4142135623730950488 / 2.0;
constexpr double cut_in = 4.0;
constexpr double rated = 11.0;
constexpr double cut_out = 25.0;
constexpr double mwh_at_rated = 87600.0;
constexpr double cutoff = 8.0;
constexpr double degrees = 180.0 / 3.1415926535897932385;
using Deficits = std::array<std::array<double, directions>, turbines>;

struct WindMoments {
    double moments[directions][speeds + 1][4]{};

    WindMoments() {
        for (int direction = 0; direction < directions; ++direction) {
            for (int i = 0; i < speeds; ++i) {
                double term = conditional_speed_probability[direction][i];
                for (int m = 0; m < 4; ++m) {
                    moments[direction][i + 1][m] = moments[direction][i][m] + term;
                    term *= wind_speed[i];
                }
            }
        }
    }
} wind;

double expected_power(int dir, double fraction) {
    if (fraction * wind_speed[speeds - 1] < cut_in) return 0.0;
    const int lo = std::lower_bound(wind_speed, wind_speed + speeds, cut_in / fraction) - wind_speed;
    const int hi = std::lower_bound(wind_speed, wind_speed + speeds, rated / fraction) - wind_speed;
    const auto &left = wind.moments[dir][lo];
    const auto &right = wind.moments[dir][hi];
    const double cubic =
        ((fraction * (right[3] - left[3]) - 3 * cut_in * (right[2] - left[2])) * fraction
            + 3 * cut_in * cut_in * (right[1] - left[1])) * fraction
        - cut_in * cut_in * cut_in * (right[0] - left[0]);
    return cubic / ((rated - cut_in) * (rated - cut_in) * (rated - cut_in))
        + wind.moments[dir][speeds][0] - right[0];
}

int wrapped(int i) {
    if (i < 0) return i + directions;
    if (i >= directions) return i - directions;
    return i;
}

void add_pair(double dx, double dy, std::array<double, directions> &a,
              std::array<double, directions> &b) {
    const double r = std::hypot(dx, dy);
    if (r == 0.0) return;

    // Outside this sector the squared Gaussian tail is below exp(-64).
    // A one-bin margin covers rounding of the sector endpoints.
    static const double phi = std::atan(cutoff * k);
    static const double scale = cutoff * sigma0 / std::hypot(1.0, cutoff * k);
    double axis = 270.0 - std::atan2(dy, dx) * degrees;
    if (axis >= directions) axis -= directions;
    const double extent = r <= cutoff * sigma0
        ? 90.0 : std::min(90.0, degrees * (phi + std::asin(scale / r)));
    const int first = static_cast<int>(std::floor(axis - extent)) - 1;
    const int last = static_cast<int>(std::ceil(axis + extent)) + 1;
    for (int w = first; w <= last; ++w) {
        const int d = wrapped(w);
        const double x = dx * wind_cos[d] - dy * wind_sin[d];
        if (x <= 0.0) continue;
        const double y = dx * wind_sin[d] + dy * wind_cos[d];
        const double sigma = sigma0 + k * x;
        const double z = y / sigma;
        const double f = 1.0 - std::sqrt(1.0 - ct * diameter * diameter / (8.0 * sigma * sigma));
        const double delta2 = f * f * std::exp(-z * z);
        a[d] += delta2;
        b[wrapped(d + directions / 2)] += delta2;
    }
}

double power_without_shortcuts(double fraction, int direction) {
    double total = 0.0;
    for (int i = 0; i < speeds; ++i) {
        double u = fraction * wind_speed[i];
        double contribution = 0.0;
        if (u >= cut_in && u < rated) {
            double p = (u - cut_in) / (rated - cut_in);
            contribution = p * p * p;
        } else if (u >= rated && u < cut_out) {
            contribution = 1.0;
        }
        total += conditional_speed_probability[direction][i] * contribution;
    }
    return total;
}
}

extern "C" double iea37_aep_mwh(const double *points) {
    Deficits loss{};
    for (int i = 0; i < turbines; ++i) {
        for (int j = 0; j < i; ++j) {
            add_pair(points[2 * i] - points[2 * j], points[2 * i + 1] - points[2 * j + 1],
                     loss[i], loss[j]);
        }
    }
    double total = 0.0;
    for (int i = 0; i < turbines; ++i) {
        for (int d = 0; d < directions; ++d) {
            const double fraction = 1.0 - std::sqrt(loss[i][d]);
            total += wind_probability[d] * expected_power(d, fraction);
        }
    }
    return total * mwh_at_rated;
}

extern "C" double iea37_full_mwh(const double *points) {
    double total = 0.0;
    for (int d = 0; d < directions; ++d) {
        double x[turbines], y[turbines];
        for (int i = 0; i < turbines; ++i) {
            x[i] = points[2 * i] * wind_cos[d] - points[2 * i + 1] * wind_sin[d];
            y[i] = points[2 * i] * wind_sin[d] + points[2 * i + 1] * wind_cos[d];
        }
        for (int i = 0; i < turbines; ++i) {
            double loss = 0.0;
            for (int j = 0; j < turbines; ++j) {
                const double dx = x[i] - x[j];
                if (dx <= 0.0) continue;
                const double sigma = sigma0 + k * dx;
                const double z = (y[i] - y[j]) / sigma;
                const double delta = (1.0 - std::sqrt(1.0 - ct * diameter * diameter /
                    (8.0 * sigma * sigma))) * std::exp(-0.5 * z * z);
                loss += delta * delta;
            }
            total += wind_probability[d] * power_without_shortcuts(1.0 - std::sqrt(loss), d);
        }
    }
    return total * mwh_at_rated;
}
