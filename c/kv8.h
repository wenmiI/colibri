/* kv8.h -- K/V rows in int8 with a scale a row, as vk_chain.c's KV8 rings hold them
 * (vkc_relattn_kv8, chain_cp2q8.comp): a row's scale is its largest magnitude / 127, a code
 * round-half-even(x / scale) in [-127, 127]; a row of zeros has scale 0 and codes 0. */
#ifndef COLI_KV8_H
#define COLI_KV8_H
#include <math.h>
#include <stdint.h>
static inline void kv8_pack_rows(int8_t *codes, float *scales, const float *x, int64_t rows, int hd) {
    for (int64_t r = 0; r < rows; r++) {
        const float *xr = x + r * hd;
        float amax = 0.f;
        for (int d = 0; d < hd; d++) amax = fmaxf(amax, fabsf(xr[d]));
        const float inv = amax > 0.f ? 127.f / amax : 0.f;
        for (int d = 0; d < hd; d++) {
            float v = nearbyintf(xr[d] * inv);
            codes[r * hd + d] = (int8_t)(v > 127.f ? 127 : v < -127.f ? -127 : v);
        }
        scales[r] = amax / 127.f;
    }
}
static inline void kv8_unpack_rows(float *x, const int8_t *codes, const float *scales, int64_t rows, int hd) {
    for (int64_t r = 0; r < rows; r++)
        for (int d = 0; d < hd; d++) x[r * hd + d] = (float)codes[r * hd + d] * scales[r];
}
#endif
