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
/* KV4 (vkc_relattn_kv4, chain_cp2q4.comp): a scale a group of 32 values, its largest magnitude / 7, a code
 * round-half-even(x / scale) in [-7, 7] stored + 8, two a byte (the first in the low nibble); hd a multiple of 32,
 * scales[r * hd / 32 + g] */
static inline void kv4_pack_rows(uint8_t *codes, float *scales, const float *x, int64_t rows, int hd) {
    for (int64_t r = 0; r < rows; r++)
        for (int g = 0; g < hd / 32; g++) {
            const float *xg = x + r * hd + g * 32;
            float amax = 0.f;
            for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(xg[k]));
            const float inv = amax > 0.f ? 7.f / amax : 0.f;
            for (int k = 0; k < 32; k += 2) {
                float a = nearbyintf(xg[k] * inv), b = nearbyintf(xg[k + 1] * inv);
                a = a > 7.f ? 7.f : a < -7.f ? -7.f : a; b = b > 7.f ? 7.f : b < -7.f ? -7.f : b;
                codes[(r * hd + g * 32 + k) / 2] = (uint8_t)((int)a + 8) | (uint8_t)(((int)b + 8) << 4);
            }
            scales[r * (hd / 32) + g] = amax / 7.f;
        }
}
static inline void kv8_unpack_rows(float *x, const int8_t *codes, const float *scales, int64_t rows, int hd) {
    for (int64_t r = 0; r < rows; r++)
        for (int d = 0; d < hd; d++) x[r * hd + d] = (float)codes[r * hd + d] * scales[r];
}
#endif
