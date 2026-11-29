// Geometry and spacing repair for the public IEA Wind Task 37 Case 4.
#include "case4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>

extern "C" double iea37_aep_mwh(const double *);
extern "C" double iea37_full_mwh(const double *);

namespace {
using namespace case4;

struct Point { double x, y; };

using Layout = std::array<Point, turbines>;

struct Polygon {
    const Point *vertices;
    std::size_t size;

    const Point *begin() const { return vertices; }
    const Point *end() const { return vertices + size; }
};

#include "data/geometry.hpp"

struct Extents {
    Point lower{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    Point upper{-lower.x, -lower.y};
    Extents() {
        for (const auto &polygon : parcels) {
            for (auto point : polygon) {
                lower.x = std::min(lower.x, point.x);
                lower.y = std::min(lower.y, point.y);
                upper.x = std::max(upper.x, point.x);
                upper.y = std::max(upper.y, point.y);
            }
        }
    }
};

const Extents extents;

double squared_distance(Point a, Point b) {
    const double dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}

bool contains(const Polygon &polygon, Point point) {
    bool inside = false;
    for (std::size_t i = 0; i < polygon.size; ++i) {
        const Point a = polygon.vertices[i];
        const Point b = polygon.vertices[(i + 1) % polygon.size];
        if ((a.y > point.y) != (b.y > point.y)
            && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
    }
    return inside;
}

Point nearest_on_segment(Point a, Point b, Point point) {
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double length_squared = dx * dx + dy * dy;
    if (length_squared == 0.0)
        return a;
    const double t = std::clamp(((point.x - a.x) * dx + (point.y - a.y) * dy) / length_squared,
                                0.0, 1.0);
    return {a.x + t * dx, a.y + t * dy};
}

Point project(Point point) {
    for (const auto &polygon : parcels)
        if (contains(polygon, point))
            return point;
    auto best_distance = std::numeric_limits<double>::infinity();
    Point best = point;
    for (const auto &polygon : parcels) {
        for (std::size_t i = 0; i < polygon.size; ++i) {
            const auto a = polygon.vertices[i];
            const auto b = polygon.vertices[(i + 1) % polygon.size];
            const Point candidate = nearest_on_segment(a, b, point);
            const double distance = squared_distance(candidate, point);
            if (distance < best_distance) {
                best_distance = distance;
                best = candidate;
            }
        }
    }
    return best;
}

Layout decode(const double *unit) {
    Layout points;
    for (int i = 0; i < turbines; ++i) {
        points[i] = project({
            extents.lower.x + 0.5 * (unit[2 * i] + 1.0) * (extents.upper.x - extents.lower.x),
            extents.lower.y + 0.5 * (unit[2 * i + 1] + 1.0) * (extents.upper.y - extents.lower.y),
        });
    }
    return points;
}

double repair_spacing(Layout &points) {
    for (int sweep = 0; sweep < 8; ++sweep) {
        bool moved = false;
        for (int i = 0; i < turbines; ++i) {
            for (int j = 0; j < i; ++j) {
                const double dx = points[i].x - points[j].x, dy = points[i].y - points[j].y;
                const double d2 = dx * dx + dy * dy;
                if (d2 >= minimum_spacing * minimum_spacing)
                    continue;
                const double distance = std::sqrt(d2);
                const double angle = (i * turbines + j) * 2.399963229728653;
                const double ux = distance > 1e-9 ? dx / distance : std::cos(angle);
                const double uy = distance > 1e-9 ? dy / distance : std::sin(angle);
                const double shift = 0.5 * (minimum_spacing + 0.25 - distance);
                points[i] = project({points[i].x + shift * ux, points[i].y + shift * uy});
                points[j] = project({points[j].x - shift * ux, points[j].y - shift * uy});
                moved = true;
            }
        }
        if (!moved)
            return 0.0;
    }
    constexpr double minimum = minimum_spacing - spacing_tolerance;
    double residual = 0.0;
    for (int i = 0; i < turbines; ++i) {
        for (int j = 0; j < i; ++j) {
            const double d2 = squared_distance(points[i], points[j]);
            if (d2 < minimum * minimum) {
                const double shortfall = minimum_spacing - std::sqrt(d2);
                residual += shortfall * shortfall;
            }
        }
    }
    return residual;
}

void flatten(const Layout &points, double *physical) {
    for (int i = 0; i < turbines; ++i) {
        physical[2 * i] = points[i].x;
        physical[2 * i + 1] = points[i].y;
    }
}
}  // namespace

void wind_farm_start(double *unit) {
    for (int i = 0; i < case4::turbines; ++i) {
        unit[2 * i] = 2.0 * (starting_layout[i].x - extents.lower.x) / (extents.upper.x - extents.lower.x) - 1.0;
        unit[2 * i + 1] = 2.0 * (starting_layout[i].y - extents.lower.y) / (extents.upper.y - extents.lower.y) - 1.0;
    }
}

double wind_farm_score(const double *unit) {
    auto points = decode(unit);
    const double residual = repair_spacing(points);
    if (residual > 0.0)
        return 1.0 + residual / (case4::minimum_spacing * case4::minimum_spacing);
    std::array<double, case4::dimension> physical;
    flatten(points, physical.data());
    return -iea37_aep_mwh(physical.data()) / 1000.0;
}

double wind_farm_validate(const double *unit, double *physical, double *spacing, double *outside) {
    auto points = decode(unit);
    repair_spacing(points);
    flatten(points, physical);
    double spacing2 = std::numeric_limits<double>::infinity(), outside2 = 0.0;
    for (int i = 0; i < case4::turbines; ++i) {
        outside2 = std::max(outside2, squared_distance(project(points[i]), points[i]));
        for (int j = 0; j < i; ++j)
            spacing2 = std::min(spacing2, squared_distance(points[i], points[j]));
    }
    *spacing = std::sqrt(spacing2);
    *outside = std::sqrt(outside2);
    return iea37_full_mwh(physical) / 1000.0;
}
