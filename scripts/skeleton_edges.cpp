// Scan the boundary of the union of projected triangles. Each crossing retains
// its edge and interpolation fraction for differentiating contour displacement.
#include <algorithm>
#include <cmath>
#include <vector>

struct Event {
    double at, fraction;
    int a, b, step;
};

extern "C" int contour(int size, const double *xy, const int *faces, int nf, const int *edges, int ne,
                       double *out, int capacity) {
    std::vector<char> front(nf);
    for (int i = 0; i < nf; ++i) {
        const double *a = xy + 2 * faces[3 * i];
        const double *b = xy + 2 * faces[3 * i + 1];
        const double *c = xy + 2 * faces[3 * i + 2];
        front[i] = (b[0] - a[0]) * (c[1] - a[1]) > (b[1] - a[1]) * (c[0] - a[0]);
    }
    // Opposing internal edges cancel. Keep only edges bordering a back face.
    std::vector<std::vector<Event>> lines(2 * size);
    for (int i = 0; i < ne; ++i) {
        const int *e = edges + 4 * i;
        if (front[e[2]] == front[e[3]])
            continue;
        int a = e[0], b = e[1];
        if (!front[e[2]])
            std::swap(a, b);
        for (int d = 0; d < 2; ++d) {
            double u = xy[2 * a + d], v = xy[2 * b + d];
            int lo = std::max(0, int(std::ceil(std::min(u, v) - 0.5)));
            int hi = std::min(size, int(std::ceil(std::max(u, v) - 0.5)));
            for (int j = lo; j < hi; ++j) {
                double t = (j + 0.5 - u) / (v - u);
                double x = xy[2 * a + 1 - d] * (1 - t) + xy[2 * b + 1 - d] * t;
                lines[d * size + j].push_back({x, t, a, b, (u < v ? 1 : -1) * (d ? -1 : 1)});
            }
        }
    }
    int count = 0;
    for (int i = 0; i < 2 * size; ++i) {
        auto &line = lines[i];
        std::sort(line.begin(), line.end(), [](const Event &a, const Event &b) { return a.at < b.at; });
        int winding = 0;
        for (const Event &e : line) {
            int before = winding;
            winding += e.step;
            if (before && winding)
                continue;
            double dx = xy[2 * e.b] - xy[2 * e.a], dy = xy[2 * e.b + 1] - xy[2 * e.a + 1];
            if ((i < size) != (std::abs(dx) > std::abs(dy)))
                continue;
            if (count == capacity)
                return -1;
            double norm = std::hypot(dx, dy);
            double *row = out + 5 * count++;
            row[0] = e.a;
            row[1] = e.b;
            row[2] = e.fraction;
            row[3] = dy / norm;
            row[4] = -dx / norm;
        }
    }
    return count;
}
