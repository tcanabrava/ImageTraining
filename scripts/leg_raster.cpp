// Union of projected triangles on a square subpixel grid, one silhouette per pose.
#include <algorithm>
#include <cmath>

extern "C" void paint(const float *xy, const int *faces, int nf, int nv, int count,
                      int size, int factor, unsigned char *masks) {
    for (int i = 0; i < count; ++i, xy += 2 * nv, masks += size * size) {
        for (int j = 0; j < nf; ++j) {
            float x[3], y[3];
            for (int k = 0; k < 3; ++k) {
                int v = 2 * faces[j * 3 + k];
                x[k] = xy[v] * factor - .5f;
                y[k] = xy[v+1] * factor - .5f;
            }
            int lo = std::max(0, int(std::ceil(std::min({y[0], y[1], y[2]}))));
            int hi = std::min(size, int(std::ceil(std::max({y[0], y[1], y[2]}))));
            for (int row = lo; row < hi; ++row) {
                float a = size, b = 0;
                for (int k = 0; k < 3; ++k) {
                    int h = (k + 1) % 3;
                    if ((y[k] > row) == (y[h] > row)) continue;
                    float t = (row - y[k]) / (y[h] - y[k]);
                    float col = x[k] + t * (x[h] - x[k]);
                    a = std::min(a, col);
                    b = std::max(b, col);
                }
                int start = std::max(0, int(std::ceil(a)));
                int end = std::min(size, int(std::ceil(b)));
                for (int col = start; col < end; ++col) masks[row * size + col] = 1;
            }
        }
    }
}
