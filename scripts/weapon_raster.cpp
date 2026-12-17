// Orthographic triangle rasterizer. Vertices carry screen XYZ and neutral UV,
// all measured in pixels. Coverage is averaged on a regular subpixel grid.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void project_weapon(const double *vertices, const int *faces, int count,
                               const uint8_t *texture, int tw, int th,
                               uint8_t *image, int w, int h, int samples) {
    const int stride = w * samples;
    std::vector<double> depth(stride * h * samples, std::numeric_limits<double>::infinity());
    std::vector<int> pixel(depth.size(), -1);
    for (int i = 0; i < count; ++i) {
        const double *a = vertices + 5 * faces[3*i];
        const double *b = vertices + 5 * faces[3*i+1];
        const double *c = vertices + 5 * faces[3*i+2];
        const double bx = b[0]-a[0], by = b[1]-a[1], cx = c[0]-a[0], cy = c[1]-a[1];
        const double det = bx * cy - by * cx;
        if (std::abs(det) < 1e-10) continue;
        auto lower = [&](int d) {
            return std::max(0, int(std::floor(samples * std::min({a[d],b[d],c[d]}))));
        };
        auto upper = [&](int d) {
            return std::min((d ? h : w) * samples, int(std::ceil(samples * std::max({a[d],b[d],c[d]}))));
        };
        const int right = upper(0), bottom = upper(1);
        for (int y = lower(1); y < bottom; ++y) {
            const double dy = (y + 0.5)/samples - a[1];
            for (int x = lower(0); x < right; ++x) {
                const double dx = (x + 0.5)/samples - a[0];
                const double u = (dx * cy - dy * cx)/det, v = (dy * bx - dx * by)/det;
                if (u < -1e-9 || v < -1e-9 || u + v > 1+1e-9) continue;
                auto interp = [&](int d) { return a[d]*(1-u-v) + b[d]*u + c[d]*v; };
                const int k = y*stride+x;
                const double z = interp(2);
                if (z >= depth[k]) continue;
                depth[k] = z;
                pixel[k] = std::clamp(int(interp(4)),0,th-1)*tw + std::clamp(int(interp(3)),0,tw-1);
            }
        }
    }
    for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
        int n=0, sum[3]={};
        for (int j=0; j<samples; ++j) for (int i=0; i<samples; ++i) {
            int p = pixel[(y*samples+j)*stride+x*samples+i];
            if (p < 0) continue;
            ++n;
            for (int d=0; d<3; ++d) sum[d] += texture[p*3+d];
        }
        if (!n) continue;
        auto *out = image + 4*(y*w+x);
        for (int d=0; d<3; ++d) out[d] = (sum[d]+n/2)/n;
        out[3] = (255*n + samples*samples/2)/(samples*samples);
    }
}
