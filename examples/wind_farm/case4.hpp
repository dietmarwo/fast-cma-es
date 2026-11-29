#pragma once

namespace case4 {
constexpr int turbines = 81;
constexpr int dimension = 2 * turbines;
constexpr double minimum_spacing = 396.0;
constexpr double spacing_tolerance = 1e-7;
}  // namespace case4

// Candidates use [-1,1] coordinates. Scores minimize negative feasible AEP.
extern "C" {
void wind_farm_start(double *unit_coordinates);
double wind_farm_score(const double *unit_coordinates);
double wind_farm_validate(const double *unit_coordinates, double *physical_coordinates,
                          double *min_spacing, double *outward_distance);
}
