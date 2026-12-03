/* inkling2_chain.h -- Inkling-2's layers as a dense chain on the Vulkan device (vk_chain.h).
 * Included by inkling.c in a COLI_VULKAN build after inkling_chain.h (Inkling's chain), whose
 * entry points hand an Inkling-2 model here; COLI_VK_CHAIN decides, as for Inkling.
 *
 * Why: the per-matrix path sent every dense matrix to the device a call at a time, 289 calls a
 * decode token, each a submit and a wait (0.19 ms a call on an RTX PRO 4000: 55 ms of a 510 ms
 * step, of which the matrices' bytes are about 25), and ran the attention, the residual mixes
 * and the convolutions on the CPU between them.
 *
 * What runs where, per layer, for a block of rows (decode: one row), in one frame:
 *   device: the MoE output of the layer before joins the stream (the routed sum from the host,
 *     the MLP's short convolution, the residual add); the attention's input mix of the block
 *     states and the stream (chain_ink2 mode 0: one query on a sliding layer, three on a
 *     global one), its norms, q/k/v, the relative states r, the gate and the sinks; the short
 *     convolutions of K and V (static on a sliding layer; on a global one the dynamic taps
 *     projected from the normed input, chain_ink2 mode 2); the L2 clips of q, r and k
 *     (mode 1) and V normalised without a weight; the attention (chain_relattn with its sink
 *     logits), the gate, the step's K/V rows into the device's cache, o_proj, its short
 *     convolution, the block state when a block starts, the residual, the MLP's input mix, its
 *     norm and the router's logits. Then the frame is waited for.
 *   host: the router's pick, the routed experts (the expert tier's device batch and the CPU's
 *     share, moe_ex as on the per-matrix path), the K/V rows copied into the host's cache.
 * Crossing a layer: the MLP's normed rows (D floats a row), the router logits (E a row) and
 * the K/V rows down; the routed sum (D a row) up. The last frame mixes the output (the
 * output query), normalises the last row and runs lm_head; its logits come back and the host
 * softcaps them (ink2_head_post).
 *
 * State and who owns it, as Inkling's chain keeps it: the host's K/V cache stays canonical (every
 * step's rows come back) and the device holds a mirror per layer at the host's layout (a ring of
 * the window's rows on a sliding layer, the context on a global one); the four short-convolution
 * states per layer live on the device while the chain runs and come back at the end of every
 * step. A CPU step (the chain declined) marks the positions the host wrote alone and the states
 * as the host's; the next chain step uploads them. A device lost mid-step: the state is rebuilt
 * on the CPU from the prefix record, as for Inkling, and the CPU runs from there.
 *
 * Inkling-2-Mini's loop: the layers [loop_s, loop_e) run loop_p passes, in the order the CPU's
 * ink2_layers_forward runs them, each pass from the stream that entered the loop and with its
 * own K/V mirror and convolution states (state layer v = ink_sl, the weights of layer i). From
 * the second pass every loop layer takes four messages, the mixes of the previous pass's block
 * states (its first, the loop's input, left out) and its output with the layer's four queries;
 * a low-rank gate (ink2_loop_gate: z = W [unorm(h); unorm(m)], (1 - tanh(F z)) h + tanh(G z) m)
 * mixes each into the attention's inputs (a sliding layer's one mix three ways: its q, k and v
 * then normed apart) and the MLP's.
 *
 * The routed experts in the frame (vk_dmoe.h): a step of up to VKC_DMOE_ROWS rows (decode) routes
 * on the device and computes a layer's experts there when the tier holds all of that layer's on
 * this device: Inkling-2's router (the sigmoids, the bias for the pick only, the K picks' sigmoids
 * divided by their sum times route_scale) and its SiTU-GLU experts, then on to the next layer with
 * no wait. With every layer so, a decode step is one frame. The K/V rows of such layers wait in
 * kvl (a region a state layer) for the frame's end; the books (the history, the hits, the tier's
 * heat) follow from the ids. A GGUF's NVFP4 layers keep each expert's global scale outside its
 * blocks: their entries carry it (VkcDmoe.escale; gate's and up's one number, as the tier
 * requires). TOPP and ROUTE_TRACE take the host's step.
 *
 * The chain declines (the per-matrix path runs) with several conversations at once (KV_SLOTS),
 * on a geometry outside its shaders (head dim above 256, a bias bank wider than 64, more than 9
 * taps or 15 block states), when a matrix is not on the device, and when the device refuses its
 * memory. It needs the dense matrices on the device (the per-matrix path's copies); the router,
 * the sink projection and the dynamic taps' projections go up as f32. */

#include "coli_kv_plan.h"   /* COLI_KV_PLAN: the KV for the whole context at once */
#include "kv8.h"   /* kv8_pack_rows: the int8 mirrors (COLI_VK_KV8) */
#include "vk_dmoe.h"   /* the routed experts in the frame */

/* where ch->ts holds the sink logits (after its two rows of tau): 2 R floats rounded up to a 16-byte step, so the sink
 * matmul writes at an offset the device binds. At 2 R (8 bytes past a 16-byte step for an odd R, and a decode step's R)
 * every layer's sink matmul went through temporaries and two copies: 96 copies a token, ~0.5 ms */
#define INK2C_SINK_OFF(R) ((2 * (R) + 3) & ~3)
#define INK2C_HOST 0   /* the host's convolution states are newer than the device's */
#define INK2C_BOTH 1
#define INK2C_DEV 2    /* the device's are newer: the host's copy comes down when it reads them (ink2c_sync_cs) */

typedef struct {
    int ok, failed, tried;
    int rows;                                  /* scratch capacity in rows */
    int max_t; float **hostK;                  /* the host cache the mirrors copy (COLI_INK2_KV_START=0) */
    int dt;                                    /* the positions a global layer's mirror holds (ink2c_mirror), 0 none yet */
    /* past COLI_INK2_KV_DEVICE positions a global layer's mirror is a ring of its newest dt, the older ones in the host's
     * cold store (int4, the mirror's form, a head's positions in a run: codes, then scales) and streamed to the device
     * a slice at a time (cold_k, cold_v: cold_rows positions) for vkc_relattn_cold, merged by their log-sum-exps (lse) */
    uint8_t **ck, **cv; size_t cold_cap, *cold_sz; int *cold_hi, cold_rows, cold_said, stay_said;
    VkcBuf *cold_k, *cold_v, *lse;
    size_t lent;                               /* the device memory lent to the expert tier between prompts (ink2c_lend) */
    int maxb, hmax, kvo_max, qo_max, ro_max, dyn_max;
    VkcBuf *prm;
    size_t *o_n1, *o_n2, *o_n3, *o_post, *o_qc, *o_rc, *o_relp, *o_cw[4], *o_aq, *o_mq, o_outq, o_final;
    ColiVkTensor *t_lm, **t_q, **t_k, **t_v, **t_r, **t_o, **t_ag, **t_sink, **t_router, **t_wp[2];
    VkcBuf **kc, **vc, *rings;                 /* rings: every layer's four convolution states, at o_csd */
    int *cap, *dlo, *dhi;                      /* cap: a mirror's rows, position t at t % cap (the host's own at t % its ring) */
    size_t vs_off, *o_csd, csd_n;
    int cs_where, host_zero;
    VkcBuf *x, *res, *blk, *hq, *hk, *hv, *nq, *nk, *nv, *q, *kvs, *r, *gt, *ctx, *a, *mo, *dyn, *ts, *lg, *fin;
    VkcBuf *h2d, *lgd, *kvd, *csd, *outd, *xd, *routed;
    int NS;                                    /* state layers (n_state): kc, vc, cap, dlo, dhi, o_csd by them */
    VkcDmoe dm;                                /* the routed experts in the frame (vk_dmoe.h) */
    VkcBuf *kvl; int kvl_rows;                 /* their layers' K/V rows until the frame ends, a region a state layer */
    size_t *o_rb;                              /* the router's bias in prm, by layer */
    float *escale;                             /* [L][E][2] the experts' global scales (a GGUF's NVFP4 layers), NULL none */
    VkcBuf *relpart;                           /* a decode step's split attention's partials (vkc_relattn_part), for max_t */
    unsigned long long dm_layers;              /* layer steps whose experts ran in the frame */
    ColiVkTensor **t_lg;                       /* the loop's gates, [layer][q, k, v, mlp][down, forget, gain] */
    size_t o_lq;                               /* the loop's message queries, [loop layer][q, k, v, mlp][D] */
    VkcBuf *xpre, *xprev, *pblk, *msg[4], *hn2, *lz, *lf, *lgv;
    float *host_routed;
    unsigned long long forwards;
    double host_ms;
    /* INK2_MTP on the chain (inkling2_mtp.h): a verify of vrows rows runs with snap > 0, its
     * convolutions keeping their states after each row at rings + (s+1)*snap, and leaves every
     * row's logits (softcapped) in vlog */
    int snap, vrows; float *vlog;
    int kvh, kvh_set;                          /* the K/V mirrors in float16 (ink2c_kvh_want), decided at the first */
} Ink2Chain;

static int ink2mc_capture(Model *m, int k, VkcBuf *x, int n);   /* inkling2_mtp.h */
static int ink2mc_begin(Model *m, int pb, int n);
static int ink2mc_commit(Model *m, int n);
static int ink2mc_save(Model *m, int pb, int n);
static int ink2mc_prepare(Model *m, int rows);

static void ink2c_fatal(const char *what) {
    fprintf(stderr, "[VK] inkling2 chain: %s -- stopping (COLI_VK_CHAIN=0 keeps the state on the CPU)\n", what);
    exit(1);
}
static int ink2c_maxb(const Cfg *c) {
    int blk = c->res_block > 0 ? c->res_block : 1;
    return (c->n_layers + blk - 1) / blk;
}
static int ink2c_geometry_ok(const Model *m, int say) {
    const Cfg *c = &m->c; int dr = c->d_rel, CK = c->conv_k;
    for (int i = 0; i < c->n_layers; i++) {
        const Layer *l = &m->L[i];
        int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i);
        if (!l->x2 || hd > 256 || hd < 1 || KV < 1 || H % KV || dr < 1 || dr > 64 || L_EXT(c, i) < 1 || CK < 1 || CK > 9 ||
            (c->local[i] && c->window < 1) || !c->sparse[i] || c->n_shared > 0 || ink2c_maxb(c) > 15) {
            if (say)
                fprintf(stderr, "[VK] inkling2 chain: a geometry its shaders do not take (layer %d: head dim %d, %d/%d heads, "
                                "bias bank %d x %d, %d taps, %d block states); per-matrix path\n",
                        i, hd, H, KV, dr, L_EXT(c, i), CK, ink2c_maxb(c));
            return 0;
        }
    }
    return 1;
}

/* The device bytes the chain will take beside the dense matrices (placed already by the
 * per-matrix path): the f32 router, sink and dynamic-tap projections, the parameters, the
 * convolution states, the K/V mirrors at the served context (ink_ctx_max) and the scratch of a
 * prompt chunk of 256 rows. The tier's budget leaves them (ink_vk_dense_bytes). */
/* COLI_VK_KV16 (on): the K/V mirrors in float16 (chain_relattn's KV16), where the device takes them; the host's
 * cache stays float32, so the device's attention reads each earlier position rounded to the nearest half (a step's
 * own rows stay float32). Half the mirrors' memory: twice the context in the room the plan keeps. */
static int ink2c_kvh_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_KV16"); on = !(e && *e == '0'); }
    return on;
}
/* the mirrors' bytes a float: 2 where they will be float16 (the device asked once it runs), 4 otherwise */
static size_t ink2c_kves_plan(void) { return ink2c_kvh_want() && (!vkc_ready() || vkc_relattn_kv16_ready()) ? 2 : 4; }
/* COLI_VK_KV8=1: the K/V mirrors in int8 with a scale a row (vk_chain.h's KV8, kv8.h), before float16, where
 * the device takes them and every head dim is a multiple of 4: about a quarter of float32's memory and of the
 * bytes a decode step reads. The host's cache stays float32, so the device's attention reads each earlier
 * position within a 254th of its row's largest value (a step's own rows stay float32). */
static int ink2c_kv8_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_KV8"); on = e && *e == '1'; }
    return on;
}
/* COLI_KV_PLAN_SHARE: the share of the device's free memory the mirrors planned for the whole context may take
 * (0.8; above it, the start's horizon and the growth). A long context on a small card wants most of it: Inkling-2-Mini
 * at 524288 tokens in int8 takes 8.8 GiB of the 15 an RX 9060 XT has free, at 1048576 in int4 11.05 GiB, and the tier
 * the rest, its host pool what the device leaves. At 0.5 the million-token plan kept no mirror past the start's horizon,
 * and a bench that starts there (INK2_DECODE_BENCH) ran the global layers' attention on the CPU. 0.8 still leaves a
 * fifth for the dense matrices and the experts the device holds. */
static double ink2c_plan_share(void) {
    static double v = -1;
    if (v < 0) { const char *e = getenv("COLI_KV_PLAN_SHARE"); v = e && atof(e) > 0 && atof(e) < 1 ? atof(e) : 0.8; }
    return v;
}
/* COLI_VK_KV4=1: the K/V mirrors in int4 with a scale a group of 32 (vk_chain.h's KV4, kv8.h), before int8 and
 * float16, where the device takes them and every head dim is a multiple of 32: 80 bytes a row of 128 against
 * float16's 256, so a million positions of Inkling-2-Mini's eight global state layers in about 10 GiB (float16's 32). */
static int ink2c_kv4_want(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_VK_KV4"); on = e && *e == '1'; }
    return on;
}
/* a K or V mirror's bytes a (row, KV head) as the plan counts them: int4, int8 and their scales, float16 or float32 */
static size_t ink2c_kvrow_plan(int hd) {
    if (ink2c_kv4_want() && hd % 32 == 0 && (!vkc_ready() || vkc_relattn_kv4_ready())) return (size_t)hd / 2 + (size_t)hd / 8;
    if (ink2c_kv8_want() && hd % 4 == 0 && (!vkc_ready() || vkc_relattn_kv8_ready())) return (size_t)hd + 4;
    return (size_t)hd * ink2c_kves_plan();
}
/* COLI_INK2_KV_START: the positions a global layer's K/V mirror holds at first (32768; 0: the host's whole cache,
 * planned for the whole served context where it fits, as before). The mirrors grow as a forward needs more, each to
 * twice its positions, its rows so far copied on the device, the room taken from the expert tier (vkt_give_back), and
 * shrink to what a new conversation needs after a long one, the room back to the tier (vkt_take_back). Planned for
 * the whole context, a served context of 1048576 took 11 GiB of an RX 9060 XT's 16 for the mirrors from the start, and
 * a 15K-token prompt read most of its experts from RAM: 63.1 s, against 10.3 with the context at 32768. */
/* COLI_INK2_KV_DEVICE: the positions a global layer's int4 mirror grows to at most (by default as many as half the
 * device's memory holds, every global layer's K and V; 0: the whole context). Past them the mirror is a ring of the
 * newest that many and the rest streams from the host's cold store, a slice of COLI_INK2_KV_COLD_ROWS (32768) positions
 * a submission. Every position is read at every step and an expert at about one in sixteen, so the mirrors come before
 * the tier's experts: at 262144, 500000 positions in, Inkling-2-Mini decoded at 3.3 tok/s and a 16K-token prompt there
 * took 123.9 s on an RX 9060 XT; the whole context on the device, 16.3 tok/s and 86.9 s (the stream's uploads gone).
 * Half the device: at 1048576 the mirrors took 10.7 GiB of its 16, the driver paging past them (a 40-token prompt 900000
 * positions in, 314 s). */
#define INK2C_LEND_ROWS 64   /* scratch past this many rows is a prompt's (ink2c_lend) */
static void ink2c_row_words(int kvh, int hd, size_t *cw, size_t *sw);
static int ink2c_kv_device(const Cfg *c) {
    static int v = -1;
    if (v >= 0) return v;
    const char *e = getenv("COLI_INK2_KV_DEVICE");
    if (e && *e) { v = atoi(e); if (v < 0) v = 0; return v; }
    size_t row = 0;   /* a position's bytes in every global layer's int4 K and V */
    for (int i = 0; i < c->n_state; i++)
        if (!c->local[i]) { size_t cw, sw; ink2c_row_words(3, L_HD(c, i), &cw, &sw); row += (size_t)L_KV(c, i) * (cw + sw) * 4 * 2; }
    const size_t dev = coli_vk_device_local_bytes_dev(vkc_device_now());
    v = row && dev ? (int)(dev / 2 / row < (1u << 30) ? dev / 2 / row : (1u << 30)) : 262144;
    return v;
}
static int ink2c_cold_rows(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_INK2_KV_COLD_ROWS"); v = e && *e ? atoi(e) : 32768; v = v < 1024 ? 1024 : v / 32 * 32; }
    return v;
}
static int ink2c_kv_start(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("COLI_INK2_KV_START"); v = e && *e ? atoi(e) : 32768; if (v < 0) v = 0; }
    return v;
}
/* COLI_INK2_CHUNK_ROWS: a prompt chunk's rows (1024), the room the device lacks for them taken from the expert tier
 * (ink2c_scratch), and planned beside the tier from the start (ink2c_plan_bytes); COLI_VK_CHAIN_ROWS still sets them as for every chain, from the free memory. From the free memory
 * the chunks came out of what the tier left at the first forward: 768 to 8192 rows by the served context (RX 9060 XT,
 * Inkling-2-Mini, a 15310-token prompt at --ctx 1048576: 768 rows 11.9 s, 1024 11.1, 1280 10.8, 1536 10.9, 1792 11.3,
 * 2048 12.9 with the device past its memory, which then pages). 1536 was the default until the prompts after the
 * first at ~64K: their chunks' 762 MiB (508 KiB a row) came out of the tier with the mirrors grown, and a model whose
 * experts all fit (the uncensored IQ4_XS, 3072 of 3072) lost ~300 of them to the CPU and the disk (decode 44 -> 22 tok/s,
 * the next prompts' first token 54 -> 100-120 s); at 1024 every expert stays (44 tok/s each, first tokens 57 / 41 / 40
 * s), and Inkling-2-Mini Q4_K_XL decoded 35.7 / 23.6 / 28.9 -> 36.2 / 24.2 / 32.0 tok/s, first tokens 7-17% later. */
static int ink2c_chunk_plan(void) {
    static int v = -1;
    if (v < 0) {
        const char *r = getenv("COLI_INK2_CHUNK_ROWS");
        v = r && *r ? atoi(r) : 1024;
        if (v < 1) v = 1;
        if (v > 65535) v = 65535;
    }
    return v;
}
/* ink2c_row_bytes from the configuration alone (the chain's maxima as ink2c_setup takes them) */
static size_t ink2c_row_plan(const Cfg *c) {
    size_t D = (size_t)c->hidden, kvo = 0, qo = 0, ro = 0, dyn = 0, hm = 0, CK = (size_t)c->conv_k, mb = (size_t)ink2c_maxb(c);
    for (int i = 0; i < c->n_layers; i++) {
        size_t H = (size_t)L_HEADS(c, i), KV = (size_t)L_KV(c, i), hd = (size_t)L_HD(c, i);
        if (KV * hd > kvo) kvo = KV * hd;
        if (H * hd > qo) qo = H * hd;
        if (H * (size_t)c->d_rel > ro) ro = H * (size_t)c->d_rel;
        if (H > hm) hm = H;
        if (!c->local[i] && KV * CK > dyn) dyn = KV * CK;
    }
    return (14 * D + mb * D + 4 * qo + 4 * kvo + ro + 2 * (size_t)c->n_experts + dyn + 2 + hm) * 4 + (size_t)(2 * c->topk + 2) * D * 4 +
           (c->loop_p > 1 ? ((size_t)(9 + mb) * D + (size_t)c->loop_r) * 4 : 0);
}
static size_t ink2c_plan_bytes(const Model *m) {
    const Cfg *c = &m->c;
    size_t D = (size_t)c->hidden, E = (size_t)c->n_experts, CK = (size_t)c->conv_k, b = 0, row = 0;
    /* Mirrors grow lazily with m->max_t; reserving the full 1M+ served context upfront starves
     * the Vulkan expert tier on 32 GiB cards. Reserve an initial working horizon and let
     * ink2c_mirror claim more via vkt_give_back. */
    int t = ink_ctx_max() + 8;
    if (ink2c_kv_start() > 0) {   /* the mirrors' start; the host's cache planned on its own (kv_alloc: where the RAM holds it) */
        if (t > ink2c_kv_start()) t = ink2c_kv_start();
        if (coli_kv_plan()) g_ink_kv_plan_t = ink_ctx_max() + 8;
    } else if (t > 16392) t = 16392;
    /* planned (coli_kv_plan.h): the whole served context where its mirrors take at most COLI_KV_PLAN_SHARE of the device's free
     * memory; then the host's cache is allocated at it too (g_ink_kv_plan_t, kv_alloc), so the mirrors are made
     * once and never again. Past that half, the start's horizon and the growth, as before. */
    if (coli_kv_plan() && ink2c_kv_start() <= 0) {
        const int full = ink_ctx_max() + 8;
        size_t kvb = 0;
        for (int v = 0; v < c->n_state; v++) kvb += 2 * (size_t)L_KV(c, v) * (size_t)kv_ring_rows(c, v, full) * ink2c_kvrow_plan(L_HD(c, v));
        if (kvb <= vkc_dev_avail() * ink2c_plan_share()) { t = full; g_ink_kv_plan_t = full; }
    }
    for (int v = c->n_layers; v < c->n_state; v++) {                   /* the loop's later passes' state */
        size_t kvo = (size_t)L_KV(c, v) * L_HD(c, v);
        b += (2 * kvo + 2 * D) * (CK - 1) * 4 * 2 + 2 * (size_t)L_KV(c, v) * (size_t)kv_ring_rows(c, v, t) * ink2c_kvrow_plan(L_HD(c, v));
    }
    if (c->loop_p > 1) {                                               /* the gates and the queries */
        size_t nl = (size_t)(c->loop_e - c->loop_s), r = (size_t)c->loop_r;
        b += nl * 4 * (r * 2 * D + 2 * D * r) * 4 + nl * 4 * D * 4;
    }
    for (int i = 0; i < c->n_layers; i++) {
        size_t H = (size_t)L_HEADS(c, i), KV = (size_t)L_KV(c, i), hd = (size_t)L_HD(c, i), kvo = KV * hd;
        b += (E + H) * D * 4;                                          /* router, sinks */
        if (!c->local[i]) b += 2 * KV * CK * D * 4;                   /* the dynamic taps' projections */
        b += (6 * D + H * hd + H * c->d_rel + (size_t)c->d_rel * L_EXT(c, i) + 2 * kvo * CK + 2 * D * CK) * 4;
        b += (2 * kvo + 2 * D) * (CK - 1) * 4 * 2;                     /* the states and their read-back */
        b += 2 * KV * (size_t)kv_ring_rows(c, i, t) * ink2c_kvrow_plan((int)hd);         /* the K/V mirror */
        size_t r1 = (14 * D + 3 * H * hd + 4 * kvo + H * c->d_rel + 2 * E + KV * CK + 2 * H) * 4;
        if (r1 > row) row = r1;
    }
    if (c->loop_p > 1) row += ((size_t)(7 + ink2c_maxb(c)) * D + (size_t)c->loop_r) * 4;   /* a row's loop scratch */
    {   /* the split attention's partials at the planned context (ink2c_mirror) */
        size_t hm = 0, hdm = 0;
        for (int i = 0; i < c->n_layers; i++) { if ((size_t)L_HEADS(c, i) > hm) hm = L_HEADS(c, i); if ((size_t)L_HD(c, i) > hdm) hdm = L_HD(c, i); }
        b += (size_t)VKC_DMOE_ROWS * hm * (((size_t)t + 127) / 128) * (hdm + 2) * 4;
    }
    /* a prompt chunk's rows: ink2c_chunk_plan's (the tier leaves their room; without it the chunk took it back from the
     * tier at the first long prompt), or 256 where COLI_VK_CHAIN_ROWS decides them from the free memory */
    const char *cr = getenv("COLI_VK_CHAIN_ROWS");
    if (!(cr && *cr && strcmp(cr, "auto") != 0)) return b + (size_t)ink2c_chunk_plan() * ink2c_row_plan(c) + (size_t)c->unpad_vocab * 4;
    return b + row * 256 + (size_t)c->unpad_vocab * 4 + ((size_t)ink2c_maxb(c) * D * 4) * 256;
}

static Ink2Chain *ink2c_of(Model *m) { return (Ink2Chain *)m->ink2chain; }
static Ink2Chain *ink2c_new(Model *m) {
    Ink2Chain *ch = ink2c_of(m);
    if (ch) return ch;
    if (!(ch = calloc(1, sizeof *ch))) return NULL;
    m->ink2chain = ch;
    int L = m->c.n_layers, NS = m->c.n_state;
    ch->NS = NS;
#define INK2C_ARR(f, T) (ch->f = calloc((size_t)L, sizeof(T)))
#define INK2C_ARS(f, T) (ch->f = calloc((size_t)NS, sizeof(T)))
    if (!INK2C_ARR(o_n1, size_t) || !INK2C_ARR(o_n2, size_t) || !INK2C_ARR(o_n3, size_t) || !INK2C_ARR(o_post, size_t) ||
        !INK2C_ARR(o_qc, size_t) || !INK2C_ARR(o_rc, size_t) || !INK2C_ARR(o_relp, size_t) || !INK2C_ARR(o_cw[0], size_t) ||
        !INK2C_ARR(o_cw[1], size_t) || !INK2C_ARR(o_cw[2], size_t) || !INK2C_ARR(o_cw[3], size_t) || !INK2C_ARR(o_aq, size_t) ||
        !INK2C_ARR(o_mq, size_t) || !INK2C_ARR(o_rb, size_t) || !INK2C_ARR(t_q, void *) || !INK2C_ARR(t_k, void *) || !INK2C_ARR(t_v, void *) ||
        !INK2C_ARR(t_r, void *) || !INK2C_ARR(t_o, void *) || !INK2C_ARR(t_ag, void *) || !INK2C_ARR(t_sink, void *) ||
        !INK2C_ARR(t_router, void *) || !INK2C_ARR(t_wp[0], void *) || !INK2C_ARR(t_wp[1], void *) ||
        !INK2C_ARS(kc, void *) || !INK2C_ARS(vc, void *) || !INK2C_ARS(cap, int) || !INK2C_ARS(dlo, int) ||
        !INK2C_ARS(dhi, int)) return NULL;
#undef INK2C_ARR
#undef INK2C_ARS
    if (!(ch->o_csd = calloc((size_t)4 * NS, sizeof(size_t))) || !(ch->t_lg = calloc((size_t)L * 12, sizeof(void *)))) return NULL;
    if (!(ch->ck = calloc((size_t)NS, sizeof(uint8_t *))) || !(ch->cv = calloc((size_t)NS, sizeof(uint8_t *))) ||
        !(ch->cold_hi = calloc((size_t)NS, sizeof(int))) || !(ch->cold_sz = calloc((size_t)NS, sizeof(size_t)))) return NULL;
    return ch;
}

/* A cold store array: positions cold_cap of KVH heads in int4 (the codes, then the scales), in a deleted file in
 * COLI_KV_FILE's directory where it is set (pages the kernel keeps or writes out, as the host's own K/V), else memory
 * never touched until written */
static size_t ink2c_cold_bytes(const Ink2Chain *ch, int KV, int hd) { return (size_t)KV * ch->cold_cap * ((size_t)hd / 2 + (size_t)hd / 8); }
static uint8_t *ink2c_cold_map(size_t bytes) {
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    const char *d = getenv("COLI_KV_FILE");
    if (d && *d) {
        char path[4096];
        snprintf(path, sizeof path, "%s/colibri-cold-XXXXXX", d);
        int fd = mkstemp(path);
        if (fd >= 0) {
            unlink(path);
            void *p = ftruncate(fd, (off_t)bytes) == 0 ? mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
            close(fd);
            if (p != MAP_FAILED) return (uint8_t *)p;
        }
    }
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : (uint8_t *)p;
#else
    return (uint8_t *)calloc(1, bytes);
#endif
}
static void ink2c_cold_unmap(uint8_t *p, size_t bytes) {
    if (!p) return;
#if defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)
    munmap(p, bytes);
#else
    (void)bytes; free(p);
#endif
}
/* The chain's own device memory freed (the per-matrix path's copies of the dense matrices stay). */
static void ink2c_kv_wait(int v);
static void ink2c_recall(Ink2Chain *ch);
static void ink2c_free_own(Model *m, Ink2Chain *ch) {
    ink2c_kv_wait(-1);
    if (vkc_ready()) vkc_finish();
    for (int i = 0; i < m->c.n_layers; i++) {
        ColiVkTensor **own[] = {&ch->t_sink[i], &ch->t_router[i], &ch->t_wp[0][i], &ch->t_wp[1][i]};
        for (size_t k = 0; k < sizeof own / sizeof own[0]; k++) { if (*own[k]) coli_vk_tensor_free(*own[k]); *own[k] = NULL; }
        ch->t_q[i] = ch->t_k[i] = ch->t_v[i] = ch->t_r[i] = ch->t_o[i] = ch->t_ag[i] = NULL;   /* the per-matrix path's */
        for (int k = 0; k < 12; k++) { ColiVkTensor **t = &ch->t_lg[(size_t)i * 12 + k]; if (*t) coli_vk_tensor_free(*t); *t = NULL; }
    }
    for (int v = 0; v < ch->NS; v++) { vkc_free(ch->kc[v]); vkc_free(ch->vc[v]); ch->kc[v] = ch->vc[v] = NULL; }
    ch->t_lm = NULL;
    vkc_dmoe_free(&ch->dm);
    vkc_relattn_part(NULL); vkc_free(ch->relpart); ch->relpart = NULL;
    free(ch->escale); ch->escale = NULL;
    vkc_free(ch->kvl); ch->kvl = NULL; ch->kvl_rows = 0;
    vkc_free(ch->rings); ch->rings = NULL;
    vkc_free(ch->prm); ch->prm = NULL;
    ch->max_t = 0; ch->hostK = NULL; ch->dt = 0;
    ink2c_recall(ch); ch->lent = 0;
    vkc_free(ch->cold_k); vkc_free(ch->cold_v); vkc_free(ch->lse); ch->cold_k = ch->cold_v = ch->lse = NULL;
    for (int v = 0; v < ch->NS && ch->ck; v++) {
        ink2c_cold_unmap(ch->ck[v], ch->cold_sz[v]); ink2c_cold_unmap(ch->cv[v], ch->cold_sz[v]);
        ch->ck[v] = ch->cv[v] = NULL; ch->cold_hi[v] = 0; ch->cold_sz[v] = 0;
    }
}

/* The model's parameters on the device, its tensors resolved; NULL = the chain cannot run. */
static Ink2Chain *ink2c_setup(Model *m) {
    Ink2Chain *ch = ink2c_of(m);
    if (ch && ch->tried) return ch->ok ? ch : NULL;
    if (!ch && !(ch = ink2c_new(m))) return NULL;
    ch->tried = 1;
    Cfg *c = &m->c; int L = c->n_layers, D = c->hidden, CK = c->conv_k, dr = c->d_rel, E = c->n_experts;
    if (!ink2c_geometry_ok(m, 1)) return NULL;
    vkc_relattn_t_ready();   /* chain_relattn_coop5.comp's probe, here outside every frame */
    if (!vkc_sconv_ready() || !vkc_relattn_ready() || !vkc_ink2_ready()) {
        fprintf(stderr, "[VK] inkling2 chain: chain_sconv.spv, chain_relattn.spv or chain_ink2.spv is missing; per-matrix path\n");
        return NULL;
    }
    const char *what = NULL;
    for (int i = 0; i < L && !what; i++) {
        Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
        int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd;
        if (!(ch->t_q[i] = inkc_tensor(0, l->q, D, H * hd)) || !(ch->t_k[i] = inkc_tensor(0, l->k, D, kvo)) ||
            !(ch->t_v[i] = inkc_tensor(0, l->v, D, kvo)) || !(ch->t_r[i] = inkc_tensor(0, l->r, D, H * dr)) ||
            !(ch->t_o[i] = inkc_tensor(0, l->o, H * hd, D)) || !(ch->t_ag[i] = inkc_tensor(0, l->ag, D, H * hd)))
            what = "an attention matrix";
        else if (!coli_vk_tensor_ensure_f32(&ch->t_sink[i], x2->sink, D, H, 0)) what = "a sink projection";
        else if (!coli_vk_tensor_ensure_f32(&ch->t_router[i], l->router, D, E, 0)) what = "the router";
        else if (!c->local[i] && (!coli_vk_tensor_ensure_f32(&ch->t_wp[0][i], x2->k_wp, D, KV * CK, 0) ||
                                  !coli_vk_tensor_ensure_f32(&ch->t_wp[1][i], x2->v_wp, D, KV * CK, 0)))
            what = "a dynamic convolution's projection";
        else if (c->loop_p > 1 && i >= c->loop_s && i < c->loop_e)
            for (int g = 0; g < 4 && !what; g++) {
                ColiVkTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3];
                if (!coli_vk_tensor_ensure_f32(&t[0], x2->lg_down[g], 2 * D, c->loop_r, 0) ||
                    !coli_vk_tensor_ensure_f32(&t[1], x2->lg_fgt[g], c->loop_r, D, 0) ||
                    !coli_vk_tensor_ensure_f32(&t[2], x2->lg_gain[g], c->loop_r, D, 0))
                    what = "a loop gate";
            }
    }
    if (!what && !(ch->t_lm = inkc_tensor(0, m->lm_head, D, c->unpad_vocab))) what = "lm_head";
    if (what) {
        fprintf(stderr, "[VK] inkling2 chain: %s did not reach the device; per-matrix path\n", what);
        ink2c_free_own(m, ch);
        return NULL;
    }
    /* the parameter arena: offsets, then one upload */
    size_t n = 0;
    ch->kvo_max = ch->qo_max = ch->ro_max = ch->dyn_max = ch->hmax = 0;
    for (int i = 0; i < L; i++) {
        Ink2Layer *x2 = m->L[i].x2;
        int H = L_HEADS(c, i), hd = L_HD(c, i), kvo = L_KV(c, i) * hd;
        if (kvo > ch->kvo_max) ch->kvo_max = kvo;
        if (H * hd > ch->qo_max) ch->qo_max = H * hd;
        if (H * dr > ch->ro_max) ch->ro_max = H * dr;
        if (H > ch->hmax) ch->hmax = H;
        if (!c->local[i] && L_KV(c, i) * CK > ch->dyn_max) ch->dyn_max = L_KV(c, i) * CK;
        ch->o_n1[i] = n; n += D;
        if (!c->local[i]) { ch->o_n2[i] = n; n += D; ch->o_n3[i] = n; n += D; }
        ch->o_post[i] = n; n += D;
        ch->o_qc[i] = n; n += (size_t)H * hd;
        ch->o_rc[i] = n; n += (size_t)H * dr;
        ch->o_relp[i] = n; n += (size_t)dr * L_EXT(c, i);
        ch->o_cw[0][i] = n; n += (size_t)kvo * CK; ch->o_cw[1][i] = n; n += (size_t)kvo * CK;
        ch->o_cw[2][i] = n; n += (size_t)D * CK; ch->o_cw[3][i] = n; n += (size_t)D * CK;
        ch->o_aq[i] = n; n += (size_t)x2->naq * D;
        ch->o_mq[i] = n; n += D;
        ch->o_rb[i] = n; n += (size_t)c->n_experts;
    }
    ch->o_outq = n; n += D;
    ch->o_final = n; n += D;
    ch->o_lq = n; if (c->loop_p > 1) n += (size_t)(c->loop_e - c->loop_s) * 4 * D;
    float *arena = calloc(n, sizeof(float));
    if (!arena) { ink2c_free_own(m, ch); return NULL; }
    for (int i = 0; i < L; i++) {
        Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
        int H = L_HEADS(c, i), hd = L_HD(c, i), kvo = L_KV(c, i) * hd;
        if (c->local[i]) memcpy(arena + ch->o_n1[i], x2->in_ln, D * sizeof(float));
        else {
            memcpy(arena + ch->o_n1[i], x2->qin_ln, D * sizeof(float));
            memcpy(arena + ch->o_n2[i], x2->kin_ln, D * sizeof(float));
            memcpy(arena + ch->o_n3[i], x2->vin_ln, D * sizeof(float));
        }
        memcpy(arena + ch->o_post[i], x2->post_ln, D * sizeof(float));
        memcpy(arena + ch->o_qc[i], x2->q_clip, (size_t)H * hd * sizeof(float));
        memcpy(arena + ch->o_rc[i], x2->r_clip, (size_t)H * dr * sizeof(float));
        memcpy(arena + ch->o_relp[i], l->relp, (size_t)dr * L_EXT(c, i) * sizeof(float));
        /* a sliding layer's K/V taps [C][K] as sconv reads them; a global one's static taps [K][C] */
        memcpy(arena + ch->o_cw[0][i], c->local[i] ? l->k_cw : x2->k_st, (size_t)kvo * CK * sizeof(float));
        memcpy(arena + ch->o_cw[1][i], c->local[i] ? l->v_cw : x2->v_st, (size_t)kvo * CK * sizeof(float));
        memcpy(arena + ch->o_cw[2][i], l->a_cw, (size_t)D * CK * sizeof(float));
        memcpy(arena + ch->o_cw[3][i], l->m_cw, (size_t)D * CK * sizeof(float));
        if (x2->naq) memcpy(arena + ch->o_aq[i], x2->aq, (size_t)x2->naq * D * sizeof(float));
        memcpy(arena + ch->o_mq[i], x2->mq, D * sizeof(float));
        memcpy(arena + ch->o_rb[i], l->rbias, (size_t)c->n_experts * sizeof(float));
    }
    memcpy(arena + ch->o_outq, m->x2_out_query, D * sizeof(float));
    memcpy(arena + ch->o_final, m->final_norm, D * sizeof(float));
    if (c->loop_p > 1) memcpy(arena + ch->o_lq, m->x2_loopq, (size_t)(c->loop_e - c->loop_s) * 4 * D * sizeof(float));
    ch->prm = vkc_buf(n * sizeof(float), VKC_DEV);
    int ok = ch->prm && vkc_begin() && vkc_write(ch->prm, 0, arena, n * sizeof(float)) && vkc_submit(1);
    free(arena);
    if (!ok) { ink2c_free_own(m, ch); return NULL; }
    ch->maxb = ink2c_maxb(c);
    ch->csd_n = 0;   /* the states one after another, the same layout on the device and in the read-back */
    for (int v = 0; v < ch->NS; v++)
        for (int b = 0; b < 4; b++) { ch->o_csd[(size_t)b * ch->NS + v] = ch->csd_n; ch->csd_n += (size_t)ink_cs_cells(c, b, v); }
    /* INK2_MTP: room for a verify's states after each of its rows (ink2c_sconv's snap) */
    if (!(ch->rings = vkc_buf((ch->csd_n ? ch->csd_n : 1) * (g_ink2mc ? 1 + VKC_DMOE_ROWS : 1) * sizeof(float), VKC_DEV))) {
        ink2c_free_own(m, ch); return NULL;
    }
    ch->cs_where = INK2C_HOST; ch->host_zero = 0;
    ch->ok = 1;
    if (c->loop_p > 1)
        fprintf(stderr, "[VK] inkling2 chain: %d layers on the device, layers %d-%d %d passes, %.1f MiB of parameters\n",
                L, c->loop_s, c->loop_e - 1, c->loop_p, n * 4 / 1048576.0);
    else fprintf(stderr, "[VK] inkling2 chain: %d layers on the device, %.1f MiB of parameters\n", L, n * 4 / 1048576.0);
    return ch;
}

/* the scratch buffers for `rows` rows */
static int ink2c_bufs(Ink2Chain *ch, Model *m, int rows) {
    Cfg *c = &m->c; size_t D = (size_t)c->hidden, E = (size_t)c->n_experts, r = (size_t)rows;
    ch->vs_off = (r * ch->kvo_max + 63) & ~(size_t)63;
    size_t dyn = ch->dyn_max > 0 ? (size_t)ch->dyn_max : 1;
    return vkc_reserve(&ch->x, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->res, r * D * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->blk, r * ch->maxb * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->hq, r * D * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->hk, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->hv, r * D * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->nq, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->nk, r * D * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->nv, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->q, r * ch->qo_max * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->kvs, (ch->vs_off + r * ch->kvo_max) * 4, VKC_SCRATCH) && vkc_reserve(&ch->r, r * ch->ro_max * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->gt, r * ch->qo_max * 4, VKC_SCRATCH) && vkc_reserve(&ch->ctx, r * ch->qo_max * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->a, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->mo, r * D * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->dyn, r * dyn * 4, VKC_SCRATCH) && vkc_reserve(&ch->ts, (INK2C_SINK_OFF(r) + r * ch->hmax) * 4, VKC_SCRATCH) &&
           vkc_reserve(&ch->lg, r * E * 4, VKC_SCRATCH) && vkc_reserve(&ch->fin, D * 4, VKC_DEV) &&
           vkc_reserve(&ch->h2d, r * D * 4, VKC_DOWN) && vkc_reserve(&ch->lgd, r * E * 4, VKC_DOWN) &&
           vkc_reserve(&ch->kvd, 2 * r * ch->kvo_max * 4, VKC_DOWN) && vkc_reserve(&ch->csd, (ch->csd_n ? ch->csd_n : 1) * 4, VKC_DOWN) &&
           vkc_reserve(&ch->outd, (size_t)c->unpad_vocab * 4, VKC_DOWN) && vkc_reserve(&ch->routed, r * D * 4, VKC_UP) &&
           (c->loop_p <= 1 ||
            (vkc_reserve(&ch->xpre, r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->xprev, r * D * 4, VKC_SCRATCH) &&
             vkc_reserve(&ch->pblk, r * ch->maxb * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->msg[0], r * D * 4, VKC_SCRATCH) &&
             vkc_reserve(&ch->msg[1], r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->msg[2], r * D * 4, VKC_SCRATCH) &&
             vkc_reserve(&ch->msg[3], r * D * 4, VKC_SCRATCH) && vkc_reserve(&ch->hn2, r * 2 * D * 4, VKC_SCRATCH) &&
             vkc_reserve(&ch->lz, 4 * r * (size_t)c->loop_r * 4, VKC_SCRATCH) && vkc_reserve(&ch->lf, r * D * 4, VKC_SCRATCH) &&
             vkc_reserve(&ch->lgv, r * D * 4, VKC_SCRATCH)));
}
/* Prompt rows per chunk (vkc_chunk_rows): the scratch a row, and the routed experts' outputs. */
static size_t ink2c_row_bytes(const Ink2Chain *ch, const Model *m) {   /* a prompt chunk's device bytes a row */
    const Cfg *c = &m->c; size_t D = (size_t)c->hidden;
    return (14 * D + (size_t)ch->maxb * D + 4 * (size_t)ch->qo_max + 4 * (size_t)ch->kvo_max + ch->ro_max +
            2 * (size_t)c->n_experts + (size_t)ch->dyn_max + 2 + ch->hmax) * 4 + (size_t)(2 * c->topk + 2) * D * 4 +
           (c->loop_p > 1 ? ((size_t)(9 + ch->maxb) * D + (size_t)c->loop_r) * 4 : 0);
}
static int ink2c_chunk_rows(Ink2Chain *ch, Model *m) {
    const char *e = getenv("COLI_VK_CHAIN_ROWS");
    if (e && *e && strcmp(e, "auto") != 0) return vkc_chunk_rows("inkling2", ink2c_row_bytes(ch, m));
    static int said;
    const int v = ink2c_chunk_plan();
    if (!said++) {
        fprintf(stderr, "[VK] inkling2 chain: prompt chunks of up to %d rows (%.0f KiB a row, their room from the expert tier "
                        "where the device lacks it; COLI_INK2_CHUNK_ROWS sets them)\n", v, ink2c_row_bytes(ch, m) / 1024.0);
    }
    return v;
}
static VkcBuf *ink2c_dev_buf(size_t bytes) {
    /* the room from the expert tier first where the device lacks it: past its memory the driver pages the device's
     * buffers out rather than refuse one (a 122K-token prompt's mirrors grown to 131072 positions left the device
     * 275 MiB past its 16304, 644 tok/s) */
    const size_t need = bytes + ((size_t)64 << 20), av = vkc_dev_avail();
    if (av < need) vkt_give_back(need - av);
    VkcBuf *b = vkc_buf(bytes, VKC_DEV);
    if (!b) { vkt_give_back(bytes + (64u << 20)); b = vkc_buf(bytes, VKC_DEV); }
    return b;
}
/* a mirror's 32-bit words a row and KV head at its form: the codes, and the scales after every row's codes */
static void ink2c_row_words(int kvh, int hd, size_t *cw, size_t *sw) {
    *cw = kvh == 3 ? (size_t)hd / 8 : kvh == 2 ? (size_t)hd / 4 : kvh == 1 ? (size_t)hd / 2 : (size_t)hd;
    *sw = kvh == 3 ? (size_t)hd / 32 : kvh == 2 ? 1 : 0;
}
/* the split attention's partials for a mirror of dt positions: a decode step's rows (VKC_DMOE_ROWS) at its whole ring,
 * and with cold the parts past it too (ink2c_dec_parts: every cold slice of the rest of the context). An int4 ring's
 * blocks are chain_relattn_dec4.comp's (vkc_relattn_part_bytes): 128-position chunks took 651 MiB at 834764 positions. */
static size_t ink2c_part_bytes(const Ink2Chain *ch, const Cfg *c, int dt, int cold) {
    int hdmax = 0;
    for (int i = 0; i < c->n_layers; i++) if (L_HD(c, i) > hdmax) hdmax = L_HD(c, i);
    size_t b = vkc_relattn_part_bytes(VKC_DMOE_ROWS, ch->hmax, c->n_kv, hdmax, dt + 8, ch->kvh == 3);
    const int ctx = ink_ctx_max() + 8, cw = ink2c_cold_rows();
    if (cold && ctx > dt)
        b += (size_t)((ctx - dt + cw - 1) / cw) * vkc_relattn_part_bytes(VKC_DMOE_ROWS, ch->hmax, c->n_kv, hdmax, cw, 1);
    return b;
}
/* The K/V mirrors for a forward that reaches position need: a sliding layer's ring of its window, a global layer's
 * first ch->dt positions (COLI_INK2_KV_START at first, doubled to reach need, back to need after a long conversation),
 * position t at row t % cap; the host's own rows at t % its ring (kv_ring_rows at m->max_t). With COLI_INK2_KV_START=0
 * the host's layout, made again when the host's cache is (as before). read: the positions the host holds before the
 * forward (a growth past the old mirror's sends up those it could not hold). */
static int ink2c_mirror(Ink2Chain *ch, Model *m, int need, int read) {
    Cfg *c = &m->c;
    const int t0 = ink2c_kv_start();
    if (need < 1) need = 1;
    /* int4 mirrors stop at COLI_INK2_KV_DEVICE positions, a ring of the newest from there (the cold store the rest) */
    const int kd = ink2c_kv_device(c), dmax = kd > 0 && ch->kvh_set && ch->kvh == 3 ? (kd < 4096 ? 4096 : kd) : 0;
    /* no shrink under a parked conversation: it comes back at its length, and the growth back would send up every row
     * past the shrink's cap again (a title request between two turns of a 200K-token conversation: ~10 s) */
    const int parked = ink_parked_len(), keep = need > parked ? need : parked;
    if (t0 <= 0 ? ch->max_t == m->max_t && ch->hostK == m->K
                : (ch->dt >= need || (dmax && ch->dt >= dmax)) && !(ch->dt > t0 && ch->dt > 2 * keep)) return 1;
    if (!ch->kvh_set) {   /* int8 mirrors where asked (COLI_VK_KV8, every head dim a multiple of 4), else float16
                           * where the device takes them (every head dim even): kvh 2, 1, or 0 for float32 */
        int even = 1, four = 1, t32 = 1;
        for (int i = 0; i < ch->NS; i++) { even &= L_HD(c, i) % 2 == 0; four &= L_HD(c, i) % 4 == 0; t32 &= L_HD(c, i) % 32 == 0; }
        ch->kvh = ink2c_kv4_want() && t32 && vkc_relattn_kv4_ready() ? 3 : ink2c_kv8_want() && four && vkc_relattn_kv8_ready() ? 2 :
                  ink2c_kvh_want() && even && vkc_relattn_kv16_ready() ? 1 : 0;
        ch->kvh_set = 1;
        if (ch->kvh == 2) fprintf(stderr, "[VK] inkling2 chain: K/V mirrors in int8 with a scale a row (COLI_VK_KV8)\n");
        if (ch->kvh == 3) fprintf(stderr, "[VK] inkling2 chain: K/V mirrors in int4 with a scale a group of 32 (COLI_VK_KV4)\n");
    }
    vkc_relattn_kv16(ch->kvh == 1); vkc_relattn_kv8(ch->kvh == 2); vkc_relattn_kv4(ch->kvh == 3);
    /* the positions: the host's cache's, or the start doubled to reach need (from the mirrors' own: down to need's
     * after a long conversation), at most what the host can hold */
    int dt = m->max_t;
    if (t0 > 0) {
        dt = ch->dt > 0 && ch->dt < need ? ch->dt : t0;
        while (dt < need) dt = dt > (1 << 29) ? need : 2 * dt;
        const int top = m->max_t > need ? m->max_t : need;
        if (dt > top) dt = top;
        const int dm = kd > 0 && ch->kvh == 3 ? (kd < 4096 ? 4096 : kd) : 0;
        if (dm && dt > dm) dt = dm;
    }
    const int grow = t0 > 0 && ch->dt > 0;   /* the mirrors' rows so far stay: copied on the device */
    const size_t av0 = grow ? vkc_dev_avail() : 0;
    /* int4 mirrors grow only as far as the device holds them, after what the tier gives back: past that they stay a ring
     * of fewer positions and the rest streams from the cold store. Grown past the device's memory, the driver paged them
     * (a 275K-token prompt: 18.3 GiB asked of 16.3, the tier giving no more) */
    if (grow && dt > ch->dt) ink2c_recall(ch);   /* the loan back before the mirrors take room */
    if (grow && dt > ch->dt && ch->kvh == 3) {
        const size_t margin = (size_t)256 << 20;
        for (;;) {
            size_t net = 0, one = 0;
            for (int i = 0; i < ch->NS; i++) {
                const int cap = kv_ring_rows(c, i, dt);
                if (cap == ch->cap[i]) continue;
                size_t cw, sw;
                ink2c_row_words(ch->kvh, L_HD(c, i), &cw, &sw);
                const size_t nb = (size_t)L_KV(c, i) * cap * (cw + sw) * 4 * 2, ob = vkc_bytes(ch->kc[i]) + vkc_bytes(ch->vc[i]);
                net += nb > ob ? nb - ob : 0;
                if (nb > one) one = nb;
            }
            const size_t pn = ink2c_part_bytes(ch, c, dt, 0), po = vkc_bytes(ch->relpart);
            net += pn > po ? pn - po : 0;   /* relpart */
            const size_t want = net + one + margin;
            size_t av = vkc_dev_avail();
            if (av < want) { vkt_give_back(want - av); av = vkc_dev_avail(); }
            if (av >= want) break;
            if (dt / 2 <= ch->dt) { dt = ch->dt; break; }
            dt /= 2;
        }
        if (dt == ch->dt) {   /* what the tier gave for a growth that did not fit, back to it */
            const size_t av1 = vkc_dev_avail();
            if (av1 > av0 + margin) vkt_take_back(av1 - av0);
            if (!ch->cold_said && !ch->stay_said++)
                fprintf(stderr, "[VK] inkling2 chain: the K/V mirrors stay at %d positions, the device's memory full: past them the "
                                "cold store\n", dt);
            return 1;
        }
    }
    size_t was = 0, now = 0;
    for (int i = 0; i < ch->NS; i++) {
        int cap = kv_ring_rows(c, i, dt), hd = L_HD(c, i), KV = L_KV(c, i);
        if (grow && ch->kc[i] && ch->cap[i] == cap) continue;   /* a ring of its window: as it was */
        size_t cw, sw;
        ink2c_row_words(ch->kvh, hd, &cw, &sw);
        const size_t nb = (size_t)KV * cap * (cw + sw) * 4;
        if (!grow) { vkc_free(ch->kc[i]); vkc_free(ch->vc[i]); ch->kc[i] = ch->vc[i] = NULL; }
        VkcBuf *nk = ink2c_dev_buf(nb), *nv = nk ? ink2c_dev_buf(nb) : NULL;
        if (!nk || !nv) { vkc_free(nk); vkc_free(nv); ch->max_t = 0; ch->hostK = NULL; return 0; }
        if (grow && ch->kc[i]) {
            /* the rows of the positions both hold, a run a head: the codes, then the scales (the old mirror held
             * every position below its cap at row t: no position past it reached it) */
            const int co = ch->cap[i], keep = co < cap ? co : cap;
            int ok = vkc_begin();
            for (int h = 0; h < KV && ok; h++)
                for (int b = 0; b < 2 && ok; b++) {
                    VkcBuf *src = b ? ch->vc[i] : ch->kc[i], *dst = b ? nv : nk;
                    ok = vkc_copy(dst, (size_t)h * cap * cw, src, (size_t)h * co * cw, (size_t)keep * cw) &&
                         (!sw || vkc_copy(dst, (size_t)KV * cap * cw + (size_t)h * cap * sw, src, (size_t)KV * co * cw + (size_t)h * co * sw,
                                          (size_t)keep * sw));
                }
            if (!ok || !vkc_submit(1)) { vkc_free(nk); vkc_free(nv); ch->max_t = 0; ch->hostK = NULL; return 0; }
            was += vkc_bytes(ch->kc[i]) + vkc_bytes(ch->vc[i]); now += 2 * nb;
            vkc_free(ch->kc[i]); vkc_free(ch->vc[i]);
            ch->kc[i] = nk; ch->vc[i] = nv; ch->cap[i] = cap;
            /* the rows past keep the host's again (a shrink: positions past the new cap no step reads) */
            if (ch->dhi[i] > cap) ch->dhi[i] = cap;
            if (ch->dlo[i] >= ch->dhi[i]) ch->dlo[i] = ch->dhi[i] = 0;
            /* a growth to positions the old mirror never held that the host does: a conversation a shrink left
             * behind (a short request between its turns took the device, park.h) back at a longer one. Their rows go
             * up at the next forward; without them its attention read the shrink's leftovers past the old cap
             * (2026-12-03: a 36,820-token conversation after a title request forgot its last 4,052 positions) */
            const int hi = read < cap ? read : cap;
            if (cap > co && hi > co) {
                if (ch->dlo[i] >= ch->dhi[i]) ch->dlo[i] = co;
                else if (ch->dlo[i] > co) ch->dlo[i] = co;
                if (ch->dhi[i] < hi) ch->dhi[i] = hi;
            }
            continue;
        }
        ch->kc[i] = nk; ch->vc[i] = nv; ch->cap[i] = cap;
        /* the positions the host holds go up at the next forward: a ring's last cap of them (all its slots held
         * something before only past cap positions; a fresh engine's 40 rings of 1024 rows went up packed for nothing) */
        ch->dlo[i] = cap < m->max_t && m->kv_len > cap ? m->kv_len - cap : 0; ch->dhi[i] = m->kv_len;
        if (g_ink_bench_base && (cap >= m->max_t || !c->local[i])) {   /* INK2_DECODE_BENCH: the zeros made here, not read from the host's cache */
            if (!vkc_begin() || !vkc_zero(ch->kc[i], 0, nb / 4) || !vkc_zero(ch->vc[i], 0, nb / 4) || !vkc_submit(1)) {
                ch->max_t = 0; ch->hostK = NULL; return 0;
            }
            ch->dlo[i] = ch->dhi[i] = 0;
        }
    }
    if (grow && dt != ch->dt) {
        /* the device's free memory as it was before (the prompt chunk's room): what the old mirrors leave past it back
         * to the expert tier */
        const size_t av1 = vkc_dev_avail(), back = av1 > av0 + ((size_t)64 << 20) ? vkt_take_back(av1 - av0) : 0;
        fprintf(stderr, "[VK] inkling2 chain: the K/V mirrors %s from %d to %d positions (%+.1f MiB; %.1f MiB back to the expert tier)\n",
                dt > ch->dt ? "grow" : "shrink", ch->dt, dt, ((double)now - (double)was) / 1048576.0, back / 1048576.0);
    }
    /* the split attention's partials: a decode step's rows (VKC_DMOE_ROWS) at the whole context;
     * without them every step's attention runs whole, as before */
    vkc_relattn_part(NULL); vkc_free(ch->relpart);
    ch->relpart = ink2c_dev_buf(ink2c_part_bytes(ch, c, dt, 0));
    ch->max_t = m->max_t; ch->hostK = m->K; ch->dt = t0 > 0 ? dt : 0;
    return 1;
}
/* the loan back from the tier before the chain allocates again: exactly what it lent (the driver's budget counts the
 * tier's blocks late, so free memory read from it let the loan grow at every prompt: 2742 -> 2855 -> 2968 places) */
static void ink2c_recall(Ink2Chain *ch) {
    if (!ch->lent) return;
    const size_t got = vkt_give_back(ch->lent);
    ch->lent = got >= ch->lent ? 0 : ch->lent - got;
}
static int ink2c_scratch(Ink2Chain *ch, Model *m, int rows) {
    if (rows < ch->rows) rows = ch->rows;   /* the layout of the widest step so far: ch->rows is its stride */
    if (rows > INK2C_LEND_ROWS && rows > ch->rows) ink2c_recall(ch);   /* a prompt's rows: the loan back first */
    if (rows > ch->rows) {   /* the room for the rows past the widest so far, from the expert tier where the device lacks it:
                              * past its memory the driver pages the device's buffers (2048-row chunks 12.9 s against 10.9) */
        const size_t need = (size_t)(rows - ch->rows) * ink2c_row_bytes(ch, m) + ((size_t)(rows > INK2C_LEND_ROWS ? 256 : 16) << 20),
                     av = vkc_dev_avail();
        if (av < need) vkt_give_back(need - av);
    }
    if (!ink2c_bufs(ch, m, rows)) return 0;
    if (ch->rows < rows) {
        float *hr = realloc(ch->host_routed, (size_t)rows * m->c.hidden * sizeof(float));
        if (!hr) return 0;
        ch->host_routed = hr; ch->rows = rows;
    }
    return 1;
}

/* COLI_INK2_LEND=1 (off): at a decode step after a prompt, the prompt chunk's device buffers go (ink2c_bufs', the
 * grouped GEMMs' rows, all in the VKC_SCRATCH pool so their blocks go back to the driver) and their room is lent to the
 * expert tier (vkt_lend), which fills it with copies of its host pool's hottest experts (their pool copies kept); the
 * next prompt takes exactly that back (ink2c_recall: the tier drops those copies first). RX 9060 XT, Inkling-2-Mini: a
 * cold tier's decode 32 -> 37 tok/s (88% -> 95% of a step's experts on the device); served, once requests have warmed
 * the tier, 99.6% are there already and decode is 41 tok/s either way, while a recall's 256 MiB blocks took 25-76 of
 * the tier's own residents to the host pool, read again from disk. So it stays off. */
static int ink2c_lend_on(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("COLI_INK2_LEND"); on = e && *e == '1'; }
    return on;
}
static void ink2c_lend(Ink2Chain *ch, Model *m) {
    if (!ink2c_lend_on() || ch->rows <= INK2C_LEND_ROWS) return;
    ink2c_kv_wait(-1);
    if (!vkc_finish()) return;
    const size_t held = vkc_dev_pool_bytes(1);
    VkcBuf **dev[] = {&ch->x, &ch->res, &ch->blk, &ch->hq, &ch->hk, &ch->hv, &ch->nq, &ch->nk, &ch->nv, &ch->q, &ch->kvs, &ch->r,
                      &ch->gt, &ch->ctx, &ch->a, &ch->mo, &ch->dyn, &ch->ts, &ch->lg, &ch->xpre, &ch->xprev, &ch->pblk, &ch->msg[0],
                      &ch->msg[1], &ch->msg[2], &ch->msg[3], &ch->hn2, &ch->lz, &ch->lf, &ch->lgv, &ch->lse, &ch->dm.y};
    for (size_t k = 0; k < sizeof dev / sizeof dev[0]; k++) { vkc_free(*dev[k]); *dev[k] = NULL; }
    vkc_moe_rows_free(&ch->dm.rows);
    ch->rows = 0;   /* the next step's scratch at its own rows (the host's buffers keep theirs) */
    /* what the scratch pool gave the driver back (its blocks, exact: the driver's budget counts a freed block later) */
    const size_t now = vkc_dev_pool_bytes(1), freed = held > now ? held - now : 0, margin = (size_t)128 << 20;
    if (freed > margin) ch->lent += vkt_lend(freed - margin);
}

/* ---- state between the host and the device (inkling_chain.h's, for Inkling-2) ---- */
static void ink2c_host_wrote(Model *m, int zero) {
    Ink2Chain *ch = ink2c_of(m);
    if (!ch || !ch->ok) return;
    ch->cs_where = INK2C_HOST; ch->host_zero = zero;
}
static void ink2c_cpu_step(Model *m, int pos_base, int S) {
    Ink2Chain *ch = ink2c_of(m);
    if (!ch || !ch->ok) return;
    for (int i = 0; i < ch->NS; i++) if (ch->cold_hi[i] > pos_base) ch->cold_hi[i] = pos_base;   /* the host's rows from it are new */
    ch->cs_where = INK2C_HOST; ch->host_zero = 0;
    for (int i = 0; i < ch->NS; i++) {
        if (ch->dlo[i] >= ch->dhi[i]) { ch->dlo[i] = pos_base; ch->dhi[i] = pos_base + S; continue; }
        if (pos_base < ch->dlo[i]) ch->dlo[i] = pos_base;
        if (pos_base + S > ch->dhi[i]) ch->dhi[i] = pos_base + S;
    }
}
static void ink2c_kv_wait(int v);
static int ink2c_push_state(Ink2Chain *ch, Model *m) {
    Cfg *c = &m->c; int ok = 1;
    for (int i = 0; i < ch->NS; i++) if (ch->dlo[i] < ch->dhi[i]) { ink2c_kv_wait(-1); break; }   /* the host's rows it reads */
    if (ch->cs_where == INK2C_HOST) {
        if (ch->host_zero) ok = !ch->csd_n || vkc_zero(ch->rings, 0, ch->csd_n);
        else for (int i = 0; i < ch->NS && ok; i++) for (int b = 0; b < 4 && ok; b++) {
            size_t nc = (size_t)ink_cs_cells(c, b, i);
            if (nc) ok = vkc_write(ch->rings, ch->o_csd[(size_t)b * ch->NS + i], m->cs[b][i], nc * sizeof(float));
        }
        ch->cs_where = INK2C_BOTH;
    }
    for (int i = 0; i < ch->NS && ok; i++) {
        if (ch->dlo[i] >= ch->dhi[i]) continue;
        int cap = ch->cap[i], hcap = kv_ring_rows(c, i, m->max_t), hd = L_HD(c, i), KV = L_KV(c, i);
        const int held = cap < hcap ? cap : hcap;   /* the last positions both hold */
        int t0 = ch->dhi[i] - held > ch->dlo[i] ? ch->dhi[i] - held : ch->dlo[i];
        for (int t = t0; t < ch->dhi[i] && ok; ) {        /* a run of rows up to either ring's end */
            int row = t % cap, hrow = t % hcap, run = ch->dhi[i] - t < cap - row ? ch->dhi[i] - t : cap - row;
            if (run > hcap - hrow) run = hcap - hrow;
            for (int h = 0; h < KV && ok; h++) {
                size_t off = ((size_t)h * cap + row) * hd, hoff = ((size_t)h * hcap + hrow) * hd;   /* the device's, the host's */
                if (ch->kvh == 3) {   /* the host's rows in int4, the codes at an eighth of the offset, the groups' scales
                                     * after every row's codes (KV * cap * hd / 8 floats in) */
                    const size_t sbase = (size_t)KV * cap * hd / 8, ng = (size_t)run * hd / 32;
                    float *sk = malloc(ng * 2 * sizeof(float) + (size_t)run * hd), *sv = sk ? sk + ng : NULL;
                    uint8_t *qk = sk ? (uint8_t *)(sv + ng) : NULL, *qv = qk ? qk + (size_t)run * hd / 2 : NULL;
                    ok = sk != NULL;
                    if (ok) {
                        kv4_pack_rows(qk, sk, m->K[i] + hoff, run, hd); kv4_pack_rows(qv, sv, m->V[i] + hoff, run, hd);
                        ok = vkc_write(ch->kc[i], off / 8, qk, (size_t)run * hd / 2) && vkc_write(ch->kc[i], sbase + off / 32, sk, ng * sizeof(float)) &&
                             vkc_write(ch->vc[i], off / 8, qv, (size_t)run * hd / 2) && vkc_write(ch->vc[i], sbase + off / 32, sv, ng * sizeof(float));
                    }
                    free(sk);
                } else if (ch->kvh == 2) {   /* the host's rows in int8, the codes at a quarter of the offset, the rows' scales
                                     * after every row's codes (KV * cap * hd / 4 floats in) */
                    const size_t sbase = (size_t)KV * cap * hd / 4;
                    float *sk = malloc((size_t)run * 2 * sizeof(float) + (size_t)run * hd * 2), *sv = sk ? sk + run : NULL;
                    int8_t *qk = sk ? (int8_t *)(sv + run) : NULL, *qv = qk ? qk + (size_t)run * hd : NULL;
                    ok = sk != NULL;
                    if (ok) {
                        kv8_pack_rows(qk, sk, m->K[i] + hoff, run, hd); kv8_pack_rows(qv, sv, m->V[i] + hoff, run, hd);
                        ok = vkc_write(ch->kc[i], off / 4, qk, (size_t)run * hd) && vkc_write(ch->kc[i], sbase + off / hd, sk, (size_t)run * sizeof(float)) &&
                             vkc_write(ch->vc[i], off / 4, qv, (size_t)run * hd) && vkc_write(ch->vc[i], sbase + off / hd, sv, (size_t)run * sizeof(float));
                    }
                    free(sk);
                } else if (ch->kvh) {   /* the host's rows rounded to halves, at half the offset (off even: hd is) */
                    uint16_t *hk = malloc((size_t)run * hd * 2 * sizeof(uint16_t)), *hv = hk ? hk + (size_t)run * hd : NULL;
                    ok = hk != NULL;
                    if (ok) {
                        kv16_pack(hk, m->K[i] + hoff, (int64_t)run * hd); kv16_pack(hv, m->V[i] + hoff, (int64_t)run * hd);
                        ok = vkc_write(ch->kc[i], off / 2, hk, (size_t)run * hd * 2) && vkc_write(ch->vc[i], off / 2, hv, (size_t)run * hd * 2);
                    }
                    free(hk);
                } else
                    ok = vkc_write(ch->kc[i], off, m->K[i] + hoff, (size_t)run * hd * sizeof(float)) &&
                         vkc_write(ch->vc[i], off, m->V[i] + hoff, (size_t)run * hd * sizeof(float));
            }
            t += run;
        }
        ch->dlo[i] = ch->dhi[i] = 0;
    }
    return ok;
}
/* The device was lost with the newest state on it: rebuild the K/V cache and the convolution
 * states on the CPU from the `upto` positions the prefix record names, and leave the chain off. */
static int g_ink2c_mode;   /* the chain's mode before a stop (ink2c_retry brings it back) */
/* A request after the chain stopped with the device alive (vkc_frame_failed): the chain again where vkc_chain_retry
 * says so. ink2c_recover left the state on the host: every held row and the convolution states go up from it at the
 * next forward (ink2c_push_state). */
static void ink2c_retry(Model *m) {
    Ink2Chain *ch = ink2c_of(m);
    if (g_vk_chain || !ch || !ch->ok || !ch->failed || !vkc_chain_retry("inkling2")) return;
    for (int i = 0; i < ch->NS; i++) { ch->dlo[i] = 0; ch->dhi[i] = m->kv_len; }
    ch->cs_where = INK2C_HOST; ch->host_zero = 0;
    ch->failed = 0; g_vk_chain = g_ink2c_mode ? g_ink2c_mode : 1;
}
/* The device's convolution states (INK2C_DEV) down into m->cs before the host reads them: a CPU step, a pin's or a
 * park's save, a conversation's swap (inkling_chain.h's inkc_sync_cs). A lost device has none to give: ink2c_recover
 * rebuilds the states from the token ids. */
static void ink2c_sync_cs(Model *m) {
    Ink2Chain *ch = ink2c_of(m);
    if (!ch || !ch->ok || ch->failed || ch->cs_where != INK2C_DEV || !ch->csd_n || vkc_lost_any()) return;
    if (!vkc_begin() || !vkc_copy(ch->csd, 0, ch->rings, 0, ch->csd_n) || !vkc_submit(1)) return;
    Cfg *c = &m->c;
    const float *csd = (const float *)vkc_ptr(ch->csd);
    for (int i = 0; i < ch->NS; i++) for (int b = 0; b < 4; b++)
        memcpy(m->cs[b][i], csd + ch->o_csd[(size_t)b * ch->NS + i], (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    ch->cs_where = INK2C_BOTH; ch->host_zero = 0;
}
static void ink2c_recover(Model *m, int upto) {
    Ink2Chain *ch = ink2c_of(m);
    Cfg *c = &m->c; int D = c->hidden;
    if (g_vk_chain) g_ink2c_mode = g_vk_chain;
    g_vk_chain = 0;
    if (ch) ch->failed = 1;
    for (int i = 0; i < c->n_state; i++)
        for (int b = 0; b < 4; b++) memset(m->cs[b][i], 0, (size_t)ink_cs_cells(c, b, i) * sizeof(float));
    if (upto <= 0) return;
    if (m->kvp.tainted || m->kvp.len < upto || !m->kvp.fed)
        ink2c_fatal("the device was lost with a state its token ids do not describe (audio or an image)");
    fprintf(stderr, "[VK] inkling2 chain: %s; rebuilding the state of %d positions on the host's path, "
                    "which runs from here on\n", vkc_lost_any() ? "the device was lost" : "the chain stopped, the device stays", upto);
    float *x = falloc((int64_t)upto * D);
    for (int s = 0; s < upto; s++) {
        wt_row_f32(m->embed, (int64_t)m->kvp.fed[s] * D, x + (int64_t)s * D, D);
        if (m->embed_norm) rmsnorm_row(x + (int64_t)s * D, x + (int64_t)s * D, m->embed_norm, D, c->eps);
    }
    ink2_layers_forward(m, x, upto, 0);
    free(x);
}

/* ---- one layer's pieces ---------------------------------------------------------- */
static int ink2c_norm(VkcBuf *x, VkcBuf *w, size_t wo, VkcBuf *y, int rows, int D, float eps) {
    VkcNorm p = {rows, D, 1, 0, D, D, 0, D, D, (int)wo, 0, 0, eps, 1.f};
    return vkc_norm(x, w, y, &p);
}
/* a static short convolution through bank `bank` and its scale: (conv + input) / sqrt(K + 1);
 * the taps of weight layer i, the state of state layer v */
/* ink2c_sconv on x (offset 0), then y = r + x, in one dispatch where it can (vkc_sconv_add); 0 = not taken */
static int ink2c_sconv_add(Ink2Chain *ch, VkcBuf *x, int n, int C, int bank, int i, int v, const Cfg *c, VkcBuf *r, VkcBuf *y) {
    VkcSconv p = {0, n, C, c->conv_k, 0, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], ch->snap,
                  (float)sqrt((double)(c->conv_k + 1))};
    return vkc_sconv_add(x, ch->prm, ch->rings, &p, r, y);
}
static int ink2c_sconv(Ink2Chain *ch, VkcBuf *x, size_t xo, int n, int C, int bank, int i, int v, const Cfg *c) {
    /* the convolution, then the division by sqrt(K + 1) (vkc_sconv: in one pass where it can) */
    VkcSconv p = {0, n, C, c->conv_k, (int)xo, C, (int)ch->o_cw[bank][i], (int)ch->o_csd[(size_t)bank * ch->NS + v], ch->snap,
                  (float)sqrt((double)(c->conv_k + 1))};
    return vkc_sconv(x, ch->prm, ch->rings, &p);
}
/* a global layer's dynamic convolution of K (bank 0, from nk) or V (bank 1, from nv) in kvs */
static int ink2c_dconv(Ink2Chain *ch, Model *m, int i, int v, int bank, VkcBuf *xin, int n) {
    Cfg *c = &m->c; int KV = L_KV(c, i), hd = L_HD(c, i), K = c->conv_k;
    VkcInk2Dconv p = {n, KV * hd, K, hd, bank ? (int)ch->vs_off : 0, KV * hd, 0, KV * K, (int)ch->o_cw[bank][i],
                      (int)ch->o_csd[(size_t)bank * ch->NS + v], (float)sqrt((double)(2 * K + 1)), ch->snap};
    return vkc_matmul(ch->t_wp[bank][i], xin, 0, ch->dyn, 0, n) && vkc_ink2_dconv(ch->kvs, ch->dyn, ch->prm, ch->rings, &p);
}
/* A global layer's cold store holds positions [0, upto): the host's rows packed in int4 as push_state packs them (the
 * device's own may differ by a code, its division not the host's), the device's slices, the log-sum-exps made. */
static int ink2c_cold_ready(Ink2Chain *ch, Model *m, int v, int upto) {
    Cfg *c = &m->c; const int KV = L_KV(c, v), hd = L_HD(c, v);
    if (ch->kvh != 3 || hd % 32) return 0;
    if (!ch->cold_k) {
        int kvm = 0, hdm = 0;
        for (int i = 0; i < ch->NS; i++) { if (L_KV(c, i) > kvm) kvm = L_KV(c, i); if (L_HD(c, i) > hdm) hdm = L_HD(c, i); }
        ch->cold_rows = ink2c_cold_rows();
        const size_t nb = (size_t)kvm * ch->cold_rows * ((size_t)hdm / 2 + (size_t)hdm / 8);
        ch->cold_k = ink2c_dev_buf(nb); ch->cold_v = ch->cold_k ? ink2c_dev_buf(nb) : NULL;
        if (!ch->cold_v) return 0;
        ch->cold_cap = (size_t)ink_ctx_max() + 8;
        /* the partials of a decode step's cold parts beside the ring's (ink2c_dec_parts); the old buffer, which this
         * frame's steps may hold, released when the frame comes back (vkc_reserve) */
        const size_t pb = ink2c_part_bytes(ch, c, ch->dt, 1), have = vkc_bytes(ch->relpart), mg = (size_t)64 << 20;
        if (pb > have) {
            const size_t av = vkc_dev_avail();
            if (av < pb + mg) vkt_give_back(pb + mg - av);
            if (vkc_reserve(&ch->relpart, pb, VKC_DEV)) vkc_relattn_part(ch->relpart);
            else { ch->relpart = ink2c_dev_buf(ink2c_part_bytes(ch, c, ch->dt, 0)); vkc_relattn_part(ch->relpart); }
        }
    }
    if (!vkc_reserve(&ch->lse, (size_t)ch->rows * ch->hmax * 4, VKC_SCRATCH)) return 0;
    if (!ch->ck[v]) {
        ch->cold_sz[v] = ink2c_cold_bytes(ch, KV, hd);
        ch->ck[v] = ink2c_cold_map(ch->cold_sz[v]); ch->cv[v] = ch->ck[v] ? ink2c_cold_map(ch->cold_sz[v]) : NULL;
        if (!ch->cv[v]) { ink2c_cold_unmap(ch->ck[v], ch->cold_sz[v]); ch->ck[v] = NULL; return 0; }
        ch->cold_hi[v] = 0;
    }
    if (!ch->cold_said++)
        fprintf(stderr, "[VK] inkling2 chain: K/V past %d positions: the older ones from the host's cold store, %d a slice "
                        "(COLI_INK2_KV_DEVICE, COLI_INK2_KV_COLD_ROWS)\n", ch->dt, ch->cold_rows);
    if (upto > (int)ch->cold_cap) return 0;
    const int lo = ch->cold_hi[v];
    if (lo >= upto) return 1;
    ink2c_kv_wait(v);   /* the host's rows of the chunks before, from the worker */
    const int hcap = kv_ring_rows(c, v, m->max_t);
    if (hcap < upto) return 0;   /* the host's cache holds every position of a global layer */
    const size_t cb = (size_t)KV * ch->cold_cap * (hd / 2);
    for (int b = 0; b < 2; b++) {
        uint8_t *st = b ? ch->cv[v] : ch->ck[v];
        const float *src = b ? m->V[v] : m->K[v];
        for (int h = 0; h < KV; h++)
            kv4_pack_rows(st + ((size_t)h * ch->cold_cap + lo) * (hd / 2), (float *)(st + cb) + ((size_t)h * ch->cold_cap + lo) * (hd / 32),
                          src + ((size_t)h * hcap + lo) * hd, upto - lo, hd);
    }
    ch->cold_hi[v] = upto;
    return 1;
}
/* the cold store's positions [c0, c1) of state layer v into the cold buffers, in a submission of their own (the upload in
 * that frame's staging) */
static int ink2c_cold_up(Ink2Chain *ch, Model *m, int v, int c0, int c1) {
    Cfg *c = &m->c; const int KV = L_KV(c, v), hd = L_HD(c, v), CW = ch->cold_rows, nr = c1 - c0;
    const size_t cb = (size_t)KV * ch->cold_cap * (hd / 2);
    int ok = vkc_submit(0) && vkc_begin();
    for (int b = 0; b < 2 && ok; b++) {
        const uint8_t *st = b ? ch->cv[v] : ch->ck[v];
        VkcBuf *dst = b ? ch->cold_v : ch->cold_k;
        for (int h = 0; h < KV && ok; h++)
            ok = vkc_write(dst, (size_t)h * CW * hd / 8, st + ((size_t)h * ch->cold_cap + c0) * (hd / 2), (size_t)nr * (hd / 2)) &&
                 vkc_write(dst, (size_t)KV * CW * hd / 8 + (size_t)h * CW * hd / 32,
                           (const float *)(st + cb) + ((size_t)h * ch->cold_cap + c0) * (hd / 32), (size_t)nr * (hd / 32) * sizeof(float));
    }
    return ok;
}
/* The cold store's positions [0, C) into the attention a's rows in ctx: a slice a submission, each merged in by
 * vkc_relattn_cold (a prompt chunk's rows) */
static int ink2c_cold_attn(Ink2Chain *ch, Model *m, int v, const VkcRelAttn *a, int C) {
    const int CW = ch->cold_rows;
    int ok = 1;
    for (int c0 = 0; ok && c0 < C; c0 += CW) {
        const int c1 = C - c0 < CW ? C : c0 + CW;
        ok = ink2c_cold_up(ch, m, v, c0, c1) && vkc_relattn_cold(ch->q, ch->cold_k, ch->cold_v, ch->ctx, ch->ts, ch->lse, a, c0, c1, CW, 0);
    }
    return ok;
}
/* A decode step's attention past the mirror by parts (vkc_relattn_dec_part): the ring's positions C.., each cold slice's,
 * every part's partials joined once (vkc_relattn_dec_join), each part spread over the device as a decode step's is.
 * The prompt's form (the ring's part and each slice on chain_relattn_coop5.comp, a workgroup a KV head) ran a step at
 * 3.7 tok/s 300000 positions in (RX 9060 XT, Inkling-2-Mini). -1: no parts here (the caller's way). */
static int ink2c_dec_parts(Ink2Chain *ch, Model *m, int v, const VkcRelAttn *a, int C) {
    const int CW = ch->cold_rows;
    VkcRelAttn ac = *a;
    ac.cap = CW; ac.window = 0;
    const int nr = vkc_relattn_dec_blocks(a, a->pos_base + a->S - C);
    int nt = nr;
    for (int c0 = 0; nr && c0 < C; c0 += CW) {
        const int k = vkc_relattn_dec_blocks(&ac, C - c0 < CW ? C - c0 : CW);
        if (!k) return -1;
        nt += k;
    }
    if (!nr || (size_t)a->S * a->H * nt * (a->hd + 2) * sizeof(float) > vkc_bytes(ch->relpart)) return -1;
    int ok = vkc_relattn_dec_part(ch->q, ch->kc[v], ch->vc[v], ch->kvs, ch->r, ch->prm, ch->ts, a, C, 0x7fffffff, -1, 0, nt), coff = nr;
    for (int c0 = 0; ok && c0 < C; c0 += CW) {
        const int c1 = C - c0 < CW ? C : c0 + CW;
        ok = ink2c_cold_up(ch, m, v, c0, c1) &&
             vkc_relattn_dec_part(ch->q, ch->cold_k, ch->cold_v, ch->kvs, ch->r, ch->prm, ch->ts, &ac, c0, c1, c0, coff, nt);
        coff += vkc_relattn_dec_blocks(&ac, c1 - c0);
    }
    return ok && vkc_relattn_dec_join(ch->q, ch->ctx, ch->r, ch->prm, ch->ts, a, nt);
}
/* the attention from nq (and nk, nv on a global layer, or with a loop pass's messages: sep): o_proj's
 * rows into a, the step's K/V rows into state layer v's cache on the device and into kvd */
static int ink2c_attention(Ink2Chain *ch, Model *m, int i, int v, int sep, int n, int pb, VkcBuf *kvdst, size_t ko, size_t vstride) {
    Cfg *c = &m->c;
    int H = L_HEADS(c, i), KV = L_KV(c, i), hd = L_HD(c, i), kvo = KV * hd, dr = c->d_rel;
    int cap = ch->cap[v], local = c->local[i], R = ch->rows;
    size_t vs = ch->vs_off;
    VkcBuf *xk = sep ? ch->nk : ch->nq, *xv = sep ? ch->nv : ch->nq;
    int ok = vkc_matmul(ch->t_q[i], ch->nq, 0, ch->q, 0, n) && vkc_matmul(ch->t_k[i], xk, 0, ch->kvs, 0, n) &&
             vkc_matmul(ch->t_v[i], xv, 0, ch->kvs, vs, n) && vkc_matmul(ch->t_r[i], ch->nq, 0, ch->r, 0, n) &&
             vkc_matmul(ch->t_ag[i], ch->nq, 0, ch->gt, 0, n) && vkc_matmul(ch->t_sink[i], ch->nq, 0, ch->ts, (size_t)INK2C_SINK_OFF(R), n);
    if (local) ok = ok && ink2c_sconv(ch, ch->kvs, 0, n, kvo, 0, i, v, c) && ink2c_sconv(ch, ch->kvs, vs, n, kvo, 1, i, v, c);
    else ok = ok && ink2c_dconv(ch, m, i, v, 0, ch->nk, n) && ink2c_dconv(ch, m, i, v, 1, ch->nv, n);
    VkcInk2Clip qc = {n * H, hd, H, 0, H * hd, 1, (int)ch->o_qc[i], c->qk_clip};
    VkcInk2Clip rc = {n * H, dr, H, 0, H * dr, 1, (int)ch->o_rc[i], c->rel_clip};
    VkcInk2Clip kc = {n * KV, hd, KV, 0, kvo, 0, 0, c->qk_clip};
    VkcNorm vn = {n * KV, hd, KV, (int)vs, kvo, hd, (int)vs, kvo, hd, 0, 0, 2, c->eps, 1.f};
    ok = ok && vkc_ink2_clip(ch->q, ch->prm, &qc) && vkc_ink2_clip(ch->r, ch->prm, &rc) &&
         vkc_ink2_clip(ch->kvs, NULL, &kc) && vkc_norm(ch->kvs, ch->prm, ch->kvs, &vn);
    VkcRelAttn a = {n, H, KV, hd, pb, cap, local ? c->window : 0, L_EXT(c, i), dr,
                    0, H * hd, 0, H * hd, 0, 0, 0, (int)vs, kvo, 0, H * dr, (int)ch->o_relp[i], local ? R : 0,
                    (float)(1.0 / sqrt((double)hd)), 1, INK2C_SINK_OFF(R)};
    VkcEw gate = {VKC_EW_SIGMUL, n * H * hd, H * hd, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    /* a global layer past its mirror: the ring holds the newest cap positions before pb, the cold store the rest; the
     * ring's part leaves its log-sum-exps for the cold part's merge */
    const int C = !local && pb > cap ? pb - cap : 0;
    if (C && ok && !ink2c_cold_ready(ch, m, v, C)) {
        fprintf(stderr, "[VK] inkling2 chain: the cold store for %d positions of state layer %d failed\n", C, v);
        return 0;
    }
    int parted = 0;   /* a decode step's rows: by parts */
    if (C && ok && n <= VKC_DMOE_ROWS) { const int r = ink2c_dec_parts(ch, m, v, &a, C); if (r >= 0) { parted = 1; ok = r; } }
    if (!parted) {
        if (C) vkc_relattn_split(C, ch->lse, 0);
        ok = ok && vkc_relattn(ch->q, ch->kc[v], ch->vc[v], ch->ctx, ch->kvs, ch->r, ch->prm, ch->ts, &a);
        if (C) { vkc_relattn_split(0, NULL, -1); ok = ok && ink2c_cold_attn(ch, m, v, &a, C); }
    }
    ok = ok && vkc_ew(ch->ctx, ch->ctx, ch->gt, NULL, NULL, &gate);
    if (!ok) return 0;
    /* the step's rows into the cache after the attention read them: the last `cap` of them */
    int s0 = n > cap ? n - cap : 0, nr = (n - s0) * KV;
    VkcRegion *rk = malloc(sizeof *rk * (size_t)nr * 2), *rv = rk ? rk + nr : NULL;
    if (!rk) return 0;
    for (int s = s0; s < n; s++) for (int h = 0; h < KV; h++) {
        size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
        rk[(s - s0) * KV + h] = (VkcRegion){dst, src, (size_t)hd};
        rv[(s - s0) * KV + h] = (VkcRegion){dst, vs + src, (size_t)hd};
    }
    const uint32_t sb8 = (uint32_t)((size_t)KV * cap * hd / 4), sb4 = (uint32_t)((size_t)KV * cap * hd / 8);   /* the scales after the codes */
    ok = (ch->kvh == 3 ? vkc_copy_regions_q4(ch->kc[v], ch->kvs, rk, nr, sb4) && vkc_copy_regions_q4(ch->vc[v], ch->kvs, rv, nr, sb4)
          : ch->kvh == 2 ? vkc_copy_regions_q8(ch->kc[v], ch->kvs, rk, nr, sb8) && vkc_copy_regions_q8(ch->vc[v], ch->kvs, rv, nr, sb8)
          : ch->kvh ? vkc_copy_regions_h(ch->kc[v], ch->kvs, rk, nr) && vkc_copy_regions_h(ch->vc[v], ch->kvs, rv, nr)
                    : vkc_copy_regions(ch->kc[v], ch->kvs, rk, nr) && vkc_copy_regions(ch->vc[v], ch->kvs, rv, nr)) &&
         vkc_copy_regions(kvdst, ch->kvs, (VkcRegion[2]){{ko, 0, (size_t)n * kvo}, {ko + vstride, vs, (size_t)n * kvo}}, 2);
    free(rk);
    return ok && vkc_matmul(ch->t_o[i], ch->ctx, 0, ch->a, 0, n);
}
/* state layer v's new K/V rows (kv: K, then V vstride floats on) into the host's cache, as
 * ink2_attention writes them */
static void ink2c_kv_down(Ink2Chain *ch, Model *m, int v, int n, int pb, const float *kv, size_t vstride) {
    Cfg *c = &m->c;
    int KV = L_KV(c, v), hd = L_HD(c, v), kvo = KV * hd, cap = kv_ring_rows(c, v, m->max_t), s0 = n > cap ? n - cap : 0;   /* the host's ring */
    const float *vv = kv + vstride;
    for (int s = s0; s < n; s++) for (int h = 0; h < KV; h++) {
        size_t dst = ((size_t)h * cap + (size_t)(pb + s) % cap) * hd, src = (size_t)s * kvo + (size_t)h * hd;
        memcpy(m->K[v] + dst, kv + src, hd * sizeof(float));
        memcpy(m->V[v] + dst, vv + src, hd * sizeof(float));
    }
}
/* ---- the K/V rows' way back to the host off the frames' path ----
 * A prompt chunk's layer steps leave their K/V rows in kvl's region of each state layer; the host's copy (m->K,
 * m->V: what the prefix store saves and the host's own steps read) took them after the chunk, while the device
 * stood idle (RX 9060 XT, Inkling-2-Mini: ~8 MB a pass, 48 passes a 1024-row chunk, about a third of the host's
 * time in a prompt). A worker thread copies them while the next chunk runs: a layer step waits for its region's
 * copy before it is recorded (the device writes the region again then), the host's own readers of the rows wait for
 * theirs, and ink2c_forward for all before it returns. INK2_CHAIN_KV_ASYNC=0: in line, as before. */
typedef struct { Ink2Chain *ch; Model *m; int v, n, pb; const float *kv; size_t vstride; } Ink2KvJob;
#define INK2C_KVQ (4 * MAXL)
/* INK2_CHAIN_KV_THREADS (4): the workers. A layer's rows are its own arrays of the host's cache and a layer has one job
 * at most in the queue (its next is posted after ink2c_kv_wait(v)), so they share the queue in any order. One worker
 * left the end of every forward waiting ~60 ms for the last chunk's 48 copies (12.6 MB each at 1536 rows), the device
 * idle; four ~40 ms (RX 9060 XT, a 15310-token prompt served in five forwards: 293-300 -> 182-201 ms of it; the copies
 * are bound by the memory's bandwidth more than by the threads). */
#define INK2C_KVW_MAX 8
static struct {
    pthread_t th[INK2C_KVW_MAX]; pthread_mutex_t mx; pthread_cond_t cv, done;
    Ink2KvJob q[INK2C_KVQ]; unsigned head, tail, ndone;   /* taken, posted, done */
    int pending[MAXL], state;   /* state 0 not started, 1 on, -1 off */
} g_ink2kv = {.mx = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .done = PTHREAD_COND_INITIALIZER};
static void *ink2c_kvw_main(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_ink2kv.mx);
    for (;;) {
        while (g_ink2kv.head == g_ink2kv.tail) pthread_cond_wait(&g_ink2kv.cv, &g_ink2kv.mx);
        Ink2KvJob j = g_ink2kv.q[g_ink2kv.head++ % INK2C_KVQ];
        pthread_mutex_unlock(&g_ink2kv.mx);
        ink2c_kv_down(j.ch, j.m, j.v, j.n, j.pb, j.kv, j.vstride);
        pthread_mutex_lock(&g_ink2kv.mx);
        g_ink2kv.ndone++; g_ink2kv.pending[j.v]--;
        pthread_cond_broadcast(&g_ink2kv.done);
    }
    return NULL;
}
static void ink2c_kv_post(Ink2Chain *ch, Model *m, int v, int n, int pb, const float *kv, size_t vstride) {
    if (g_ink2kv.state == 0) {
        const char *e = getenv("INK2_CHAIN_KV_ASYNC"), *t = getenv("INK2_CHAIN_KV_THREADS");
        int nt = t && *t ? atoi(t) : 4, made = 0;
        if (nt < 1) nt = 1;
        if (nt > INK2C_KVW_MAX) nt = INK2C_KVW_MAX;
        if (!(e && *e == '0'))
            for (int k = 0; k < nt; k++) {
                if (pthread_create(&g_ink2kv.th[k], NULL, ink2c_kvw_main, NULL)) break;
                pthread_detach(g_ink2kv.th[k]); made++;
            }
        g_ink2kv.state = made ? 1 : -1;
    }
    if (g_ink2kv.state < 0 || v < 0 || v >= MAXL) { ink2c_kv_down(ch, m, v, n, pb, kv, vstride); return; }
    pthread_mutex_lock(&g_ink2kv.mx);
    while (g_ink2kv.tail - g_ink2kv.head >= INK2C_KVQ) pthread_cond_wait(&g_ink2kv.done, &g_ink2kv.mx);
    g_ink2kv.q[g_ink2kv.tail % INK2C_KVQ] = (Ink2KvJob){ch, m, v, n, pb, kv, vstride};
    g_ink2kv.tail++; g_ink2kv.pending[v]++;
    pthread_cond_signal(&g_ink2kv.cv);
    pthread_mutex_unlock(&g_ink2kv.mx);
}
/* state layer v's rows on the host (v < 0: every layer's) */
static void ink2c_kv_wait(int v) {
    if (g_ink2kv.state <= 0) return;
    pthread_mutex_lock(&g_ink2kv.mx);
    while (v < 0 ? g_ink2kv.ndone != g_ink2kv.tail : g_ink2kv.pending[v] > 0) pthread_cond_wait(&g_ink2kv.done, &g_ink2kv.mx);
    pthread_mutex_unlock(&g_ink2kv.mx);
}
/* the MoE output of layer i, state layer v (the host's routed sum) joining the stream: x = res + sconv(mo). The
 * in-frame experts' output (dm.y, read by nothing after) is convolved where it is; the host's sum (ch->routed, host
 * memory the device reads over PCIe) is copied to the device first */
static int ink2c_join(Ink2Chain *ch, Model *m, int i, int v, int n, VkcBuf *routed) {
    Cfg *c = &m->c; int D = c->hidden;
    VkcEw add = {VKC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    VkcBuf *mo = routed == ch->routed ? ch->mo : routed;
    if (!(mo == routed || vkc_copy(ch->mo, 0, routed, 0, (size_t)n * D))) return 0;
    if (ink2c_sconv_add(ch, mo, n, D, 3, i, v, c, ch->res, ch->x)) return 1;   /* x = res + sconv(mo), one dispatch */
    return ink2c_sconv(ch, mo, 0, n, D, 3, i, v, c) && vkc_ew(ch->x, ch->res, mo, NULL, NULL, &add);
}
/* the residual mix of the nb block states (of blk: ch->blk, or a loop pass's pblk) and `part` into y
 * with query q (at qo in prm) */
static int ink2c_mix_of(Ink2Chain *ch, VkcBuf *blk, VkcBuf *part, int nb, size_t qo, VkcBuf *y, int n, int D) {
    VkcInk2Mix p = {n, D, nb, 0, D, 0, ch->maxb * D, (int)qo, 0, D, 1e-6f, (float)(1.0 / sqrt((double)D))};
    return vkc_ink2_mix(part, blk, ch->prm, y, &p);
}
static int ink2c_mix(Ink2Chain *ch, VkcBuf *part, int nb, size_t qo, VkcBuf *y, int n, int D) {
    return ink2c_mix_of(ch, ch->blk, part, nb, qo, y, n, D);
}
/* a loop pass's gate g (0 q, 1 k, 2 v, 3 mlp) of layer i: y = (1 - tanh(F z)) h + tanh(G z) msg,
 * z = W [unorm(h); unorm(msg)] (ink2_loop_gate); y may be h */
static int ink2c_loop_gate(Ink2Chain *ch, Model *m, int i, int g, VkcBuf *h, VkcBuf *y, int n) {
    Cfg *c = &m->c; int D = c->hidden;
    ColiVkTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3];
    VkcNorm nh = {n, D, 1, 0, D, D, 0, 2 * D, D, 0, 0, VKC_NORM_NOW, c->eps, 1.f};
    VkcNorm nm = {n, D, 1, 0, D, D, D, 2 * D, D, 0, 0, VKC_NORM_NOW, c->eps, 1.f};
    VkcEw mix = {VKC_EW_LOOPGATE, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
    /* a decode step's rows: the norms into W's product and F's and G's into the mix, two dispatches (vkc_ink2_lgate) */
    if (n <= 8 && vkc_ink2_lgate(h, ch->msg[g], y, ch->lz, t[0], t[1], t[2], n, D, c->eps)) return 1;
    return vkc_norm(h, ch->prm, ch->hn2, &nh) && vkc_norm(ch->msg[g], ch->prm, ch->hn2, &nm) &&
           vkc_matmul(t[0], ch->hn2, 0, ch->lz, 0, n) && vkc_matmul(t[1], ch->lz, 0, ch->lf, 0, n) &&
           vkc_matmul(t[2], ch->lz, 0, ch->lgv, 0, n) && vkc_ew(y, ch->lf, ch->lgv, h, ch->msg[g], &mix);
}

/* a loop pass's k, v and q gates (ik -> hk, iv -> hv, iq -> hq in place) for a decode step's rows: the three z side by
 * side (each its own slice of lz), then k's and v's y, then q's (it writes what they read), three barriers where three
 * gates in turn took six; 0 = not taken (the three ink2c_loop_gate instead) */
static int ink2c_loop_gates3(Ink2Chain *ch, Model *m, int i, VkcBuf *ik, VkcBuf *iv, VkcBuf *iq, int n) {
    Cfg *c = &m->c; const int D = c->hidden, r = c->loop_r;
    if (n > 8) return 0;
    for (int g = 0; g < 3; g++) { ColiVkTensor **t = &ch->t_lg[((size_t)i * 4 + g) * 3]; if (!vkc_ink2_lgate_ok(t[0], t[1], t[2], n, D)) return 0; }
    const int gs[3] = {1, 2, 0}; VkcBuf *hs[3] = {ik, iv, iq}, *ys[3] = {ch->hk, ch->hv, ch->hq};
    for (int k = 0; k < 3; k++) {
        ColiVkTensor **t = &ch->t_lg[((size_t)i * 4 + gs[k]) * 3];
        if (!vkc_ink2_lgate_z(hs[k], ch->msg[gs[k]], ch->lz, (size_t)k * n * r, t[0], t[1], t[2], n, D, c->eps)) return -1;
    }
    for (int k = 0; k < 3; k++) {
        ColiVkTensor **t = &ch->t_lg[((size_t)i * 4 + gs[k]) * 3];
        if (!vkc_ink2_lgate_y(hs[k], ch->msg[gs[k]], ys[k], ch->lz, (size_t)k * n * r, t[0], t[1], t[2], n, D)) return -1;
    }
    return 1;
}

/* ---- the routed experts in the frame (vk_dmoe.h) ---- */
/* the step's table and buffers, 1 when a layer of it may run its experts here: not with TOPP (its
 * kept ranks are the host's), ROUTE_TRACE, or shared experts (Inkling's first, not Inkling-2) */
static int ink2c_dmoe(Ink2Chain *ch, Model *m, int rows) {
    Cfg *c = &m->c; const int E = c->n_experts;
    if (!ch->escale) {   /* the scales an expert outside its blocks, once */
        int any = 0;
        for (int i = 0; i < c->n_layers; i++) any |= m->L[i].xgsc != NULL;
        if (any && (ch->escale = calloc((size_t)c->n_layers * E * 2, sizeof(float))))
            for (int i = 0; i < c->n_layers; i++)
                for (int e = 0; m->L[i].xgsc && e < E; e++) {
                    ch->escale[((size_t)i * E + e) * 2] = m->L[i].xgsc[e];
                    ch->escale[((size_t)i * E + e) * 2 + 1] = m->L[i].xdsc[e];
                }
        if (any && !ch->escale) return 0;
        ch->dm.escale = ch->escale;
    }
    /* INK2_CHAIN_PROMPT_MOE (1; 0 off): a prompt chunk's experts in the frame too (big: the GGUF's block formats
     * through vkc_moe_rows' grouped GEMMs, SiTU-GLU and the NVFP4 layers' scales outside the blocks), instead of a
     * frame ending at every layer for the host's routing and the tier's batch. The host's step cost a 15310-token
     * prompt's every layer step a wait for the device and ~20 MB of copies both ways (RX 9060 XT, Q4_K_XL). */
    static int prompt_moe = -1;
    if (prompt_moe < 0) { const char *e = getenv("INK2_CHAIN_PROMPT_MOE"); prompt_moe = !(e && *e == '0'); }
    ch->dm.big = prompt_moe;
    if ((g_topp > 0.f && g_topp < 1.f) || rt_fp || c->n_shared > 0 ||
        !vkc_dmoe_prepare(&ch->dm, 0, c->n_layers, c->n_experts, c->topk, c->hidden, c->moe_inter, rows)) return 0;
    /* the in-frame steps' K/V rows, a region a state layer, as many rows as the step has */
    const int kr = rows > VKC_DMOE_ROWS ? rows : VKC_DMOE_ROWS;
    if (ch->kvl && ch->kvl_rows < kr) { vkc_free(ch->kvl); ch->kvl = NULL; }
    if (!ch->kvl && !(ch->kvl = vkc_buf((size_t)ch->NS * 2 * kr * ch->kvo_max * sizeof(float), VKC_DOWN))) return 0;
    if (ch->kvl_rows < kr) ch->kvl_rows = kr;
    return 1;
}
static int ink2c_dmoe_on(Ink2Chain *ch, Model *m, int i) {
    /* a GGUF's NVFP4 layer: gate's and up's scale one number an expert (the tier's start checks) */
    return vkc_dmoe_on(&ch->dm, i) && (!m->L[i].xgsc || ch->escale);
}
/* after the frame: a step whose experts ran there (layer i, state layer v), its K/V rows into the
 * host's cache and its books, as moe_ex and ink_vk_moe keep them (a loop's later passes read the
 * layer's ids as the frame left them: the last pass's) */
static void ink2c_dmoe_done(Ink2Chain *ch, Model *m, int i, int v, int n, int pb) {
    const int K = m->c.topk;
    const size_t reg = (size_t)2 * ch->kvl_rows * ch->kvo_max;
    ink2c_kv_post(ch, m, v, n, pb, (const float *)vkc_ptr(ch->kvl) + (size_t)v * reg, reg / 2);
    const int *ids = vkc_dmoe_ids(&ch->dm, i);
    m->ereq += (uint64_t)n * K; m->euse += (uint64_t)n * K;
    for (int j = 0; j < n * K; j++) {
        if (ids[j] < 0) continue;
        if (m->eusage && m->eusage[i]) m->eusage[i][ids[j]]++;
        ehit_mark(m, i, ids[j]);
    }
    vkt_dev_count(i, n, K, ids);
    ch->dm_layers++;
}

/* Every layer for S rows from host rows xh, the last row's logits (softcapped) into `logit`;
 * xh gets the rows the final norm reads (the output mix applied) when want_x. 0 = not taken:
 * xh is as it was and the caller runs the step on the CPU (after ink2c_recover when the device
 * was lost). 1 = taken. */
static int ink2c_forward_in(Model *m, float *xh, int S, int pos_base, int want_x, float *logit);
/* a step the chain declines runs on the CPU, which reads the convolution states: the device's first (ink2c_sync_cs) */
static int ink2c_forward(Model *m, float *xh, int S, int pos_base, int want_x, float *logit) {
    const int took = ink2c_forward_in(m, xh, S, pos_base, want_x, logit);
    if (!took) ink2c_sync_cs(m);
    return took;
}
static int ink2c_forward_in(Model *m, float *xh, int S, int pos_base, int want_x, float *logit) {
    if (!g_vk_chain) return 0;
    if (g_vk_chain == COLI_VK_CHAIN_PREFILL && S <= 2) return 0;   /* prompts only: decode on the CPU */
    if (m->mux_rows) return 0;
    Ink2Chain *ch = ink2c_setup(m);
    if (!ch || ch->failed) return 0;
    Cfg *c = &m->c; int D = c->hidden, L = c->n_layers, E = c->n_experts, blkn = c->res_block > 0 ? c->res_block : 1;
    if (S <= VKC_DMOE_ROWS) ink2c_lend(ch, m);   /* a decode step: a prompt's buffers to the tier until the next */
    int mirror_ok = ink2c_mirror(ch, m, pos_base + S, pos_base);
    for (int i = 0; i < ch->NS; i++) if (ch->cold_hi[i] > pos_base) ch->cold_hi[i] = pos_base;   /* this forward writes them again */
    int CH = mirror_ok ? ink2c_chunk_rows(ch, m) : 1, rows = S < CH ? S : CH;
    if (!mirror_ok || pos_base + S > m->max_t || !ink2c_scratch(ch, m, rows) ||
        (want_x && !vkc_reserve(&ch->xd, (size_t)rows * D * sizeof(float), VKC_DOWN))) {
        fprintf(stderr, "[VK] inkling2 chain: device memory for %d rows refused; per-matrix path\n", rows);
        ink2c_sync_cs(m);   /* the CPU from here on: the states it reads, before the chain lets its buffers go */
        ink2c_free_own(m, ch);
        ch->failed = 1;
        return 0;
    }
    float *xfin = want_x ? malloc((size_t)S * D * sizeof(float)) : NULL;
    if (want_x && !xfin) return 0;
    const int dmoe = ink2c_dmoe(ch, m, rows);
    vkc_relattn_part(ch->relpart);   /* a decode step's attention split over its positions */
    int *dq = dmoe ? malloc((size_t)2 * c->n_state * sizeof(int)) : NULL, ndq = 0;   /* this frame's in-frame steps (i, v) */
    if (dmoe && !dq) { free(xfin); return 0; }
    if (g_ink2mc && !ink2mc_prepare(m, rows)) {
        g_ink2mc = 0;
        fprintf(stderr, "[VK] INK2_MTP: the drafter is off from here on (plain decode)\n");
    }
    vkc_gemm_rows(ch->vrows ? 0 : -1);   /* a verify's rows get a decode step's bits */
    if (ch->vrows && (!g_ink2mc || S != ch->vrows || rows != S || !vkc_reserve(&ch->outd, (size_t)S * c->unpad_vocab * 4, VKC_DOWN) ||
                      !vkc_reserve(&ch->fin, (size_t)S * D * 4, VKC_DEV))) { free(xfin); free(dq); return 0; }
    for (int c0 = 0; c0 < S; c0 += rows) {
        if (coli_prompt_break()) { ink2c_kv_wait(-1); free(xfin); free(dq); return 0; }
        int n = S - c0 < rows ? S - c0 : rows, pb = pos_base + c0, R = ch->rows;
        if (!vkc_begin() || !vkc_write(ch->x, 0, xh + (size_t)c0 * D, (size_t)n * D * sizeof(float)) ||
            !ink2c_push_state(ch, m) || (ch->vrows && !ink2mc_save(m, pb, n)) || (g_ink2mc && !ink2mc_begin(m, pb, n))) goto lost;
        if (dmoe && !vkc_dmoe_upload(&ch->dm)) goto lost;   /* the tier's residents changed: the table again */
        ndq = 0;
        {   /* attention's tau: the global layers' log-length scale, then 1 for the sliding ones */
            float tau[2 * 512];
            float *tp = n <= 512 ? tau : malloc((size_t)2 * R * sizeof(float));
            if (!tp) goto lost;
            for (int s = 0; s < n; s++) {
                float t = 1.f;
                if (c->log_floor > 0) { double en = (double)(pb + s + 1) / c->log_floor; if (en > 1.0) t = 1.f + c->log_alpha * (float)log(en); }
                tp[s] = t;
            }
            for (int s = 0; s < n; s++) tp[n + s] = 1.f;
            int wok = vkc_write(ch->ts, 0, tp, (size_t)n * sizeof(float)) && vkc_write(ch->ts, (size_t)R, tp + n, (size_t)n * sizeof(float));
            if (tp != tau) free(tp);
            if (!wok) goto lost;
        }
        int ok = 1, pending = 0, B = 0, pi = 0, pv = 0, preB = 0, nprev = 0, prev_dev = 0, sent = 0;
        /* the steps in the CPU's order: the layers before the loop, its passes, the layers after */
        const int lp = c->loop_p > 1, ls = lp ? c->loop_s : L, le = lp ? c->loop_e : L;
        const int steps = L + (lp ? (c->loop_p - 1) * (le - ls) : 0);
        for (int st = 0; st < steps && ok; st++) {
            int i, v, pass = 0;
            if (st < le) i = v = st;
            else if (st < le + (c->loop_p - 1) * (le - ls)) {
                pass = 1 + (st - le) / (le - ls); i = ls + (st - le) % (le - ls); v = ink_sl(c, pass, i);
            } else i = v = st - (lp ? (c->loop_p - 1) * (le - ls) : 0);
            Layer *l = &m->L[i]; Ink2Layer *x2 = l->x2;
            int local = c->local[i];
            if (pending) ok = ink2c_join(ch, m, pi, pv, n, prev_dev ? ch->dm.y : ch->routed);
            if (ok && g_ink2mc) ok = ink2mc_capture(m, st, ch->x, n);   /* the stream after st layer steps */
            const int dl = dmoe && n <= ch->kvl_rows && ink2c_dmoe_on(ch, m, i);   /* its experts here, no wait */
            const int msg = lp && pass > 0;   /* a later pass: this layer's four messages */
            if (ok && lp && i == ls) {
                if (pass == 0) {   /* the loop's input stream, which every pass starts from */
                    ok = vkc_copy(ch->xpre, 0, ch->x, 0, (size_t)n * D);
                    preB = B;
                } else {   /* the last pass's output and its block states but its first, for the messages */
                    nprev = B - preB - 1;
                    ok = vkc_copy(ch->xprev, 0, ch->x, 0, (size_t)n * D) && vkc_copy(ch->x, 0, ch->xpre, 0, (size_t)n * D);
                    if (ok && nprev > 0) {
                        VkcRegion *rg = malloc(sizeof *rg * (size_t)n);
                        if (!rg) { ok = 0; break; }
                        for (int s = 0; s < n; s++)
                            rg[s] = (VkcRegion){(size_t)s * ch->maxb * D, ((size_t)s * ch->maxb + preB + 1) * D, (size_t)nprev * D};
                        ok = vkc_copy_regions(ch->pblk, ch->blk, rg, n);
                        free(rg);
                    }
                    B = preB;
                }
            }
            if (ok && msg)   /* the messages: the mixes of the last pass's blocks and output, q k v mlp */
                for (int g = 0; g < 4 && ok; g++)
                    ok = ink2c_mix_of(ch, ch->pblk, ch->xprev, nprev, ch->o_lq + ((size_t)(i - ls) * 4 + g) * D, ch->msg[g], n, D);
            /* the attention's input: the mix of the block states so far and the stream (layer 0: the stream) */
            VkcBuf *iq = ch->x, *ik = ch->x, *iv = ch->x;
            if (ok && x2->aq) {
                ok = ink2c_mix(ch, ch->x, B, ch->o_aq[i], ch->hq, n, D);
                if (ok && !local) ok = ink2c_mix(ch, ch->x, B, ch->o_aq[i] + D, ch->hk, n, D) &&
                                       ink2c_mix(ch, ch->x, B, ch->o_aq[i] + 2 * (size_t)D, ch->hv, n, D);
                iq = ch->hq; ik = local ? ch->hq : ch->hk; iv = local ? ch->hq : ch->hv;
            }
            if (ok && msg) {   /* each input gated with its message (a sliding layer's one mix three ways), q last: in place */
                const int g3 = ink2c_loop_gates3(ch, m, i, ik, iv, iq, n);
                ok = g3 > 0 || (g3 == 0 && ink2c_loop_gate(ch, m, i, 1, ik, ch->hk, n) && ink2c_loop_gate(ch, m, i, 2, iv, ch->hv, n) &&
                                ink2c_loop_gate(ch, m, i, 0, iq, ch->hq, n));
                iq = ch->hq; ik = ch->hk; iv = ch->hv;
            }
            const int sep = !local || msg;
            int added = 0;   /* the attention's output already added to the stream (ink2c_sconv_add) */
            ok = ok && ink2c_norm(iq, ch->prm, ch->o_n1[i], ch->nq, n, D, c->eps);
            if (sep) ok = ok && ink2c_norm(ik, ch->prm, local ? ch->o_n1[i] : ch->o_n2[i], ch->nk, n, D, c->eps) &&
                              ink2c_norm(iv, ch->prm, local ? ch->o_n1[i] : ch->o_n3[i], ch->nv, n, D, c->eps);
            {   /* the step's K/V rows: kvd for the host's step after this frame, kvl's region when the frame goes on
                 * (its last chunk's rows on their way to the host first) */
                const size_t reg = (size_t)2 * ch->kvl_rows * ch->kvo_max;
                if (dl) ink2c_kv_wait(v);
                ok = ok && (dl ? ink2c_attention(ch, m, i, v, sep, n, pb, ch->kvl, (size_t)v * reg, reg / 2)
                               : ink2c_attention(ch, m, i, v, sep, n, pb, ch->kvd, 0, (size_t)R * ch->kvo_max));
                /* off a block boundary the output adds to the stream: res = x + sconv(a), one dispatch where it can */
                added = ok && i % blkn != 0 && ink2c_sconv_add(ch, ch->a, n, D, 2, i, v, c, ch->x, ch->res);
                ok = ok && (added || ink2c_sconv(ch, ch->a, 0, n, D, 2, i, v, c));
            }
            /* a block boundary keeps this layer's input stream as a block state and starts the
             * stream over from the attention's output; elsewhere the output adds to it */
            if (ok && i % blkn == 0) {
                VkcRegion *rg = malloc(sizeof *rg * (size_t)n);
                if (!rg) { ok = 0; break; }
                for (int s = 0; s < n; s++) rg[s] = (VkcRegion){((size_t)s * ch->maxb + B) * D, (size_t)s * D, (size_t)D};
                ok = vkc_copy_regions(ch->blk, ch->x, rg, n) && vkc_copy(ch->res, 0, ch->a, 0, (size_t)n * D);
                free(rg);
                B++;
            } else if (ok && !added) {
                VkcEw add = {VKC_EW_ADD, n * D, D, 1, 0, 1, 0, 0, 0, 0, 0, 1.f};
                ok = vkc_ew(ch->res, ch->x, ch->a, NULL, NULL, &add);
            }
            /* the MLP's input mix (a later pass: gated with its message), its norm, the router */
            ok = ok && ink2c_mix(ch, ch->res, B, ch->o_mq[i], ch->hq, n, D) &&
                 (!msg || ink2c_loop_gate(ch, m, i, 3, ch->hq, ch->hq, n));
            /* a decode step's norm, router and pick in one dispatch (vkc_ink2_router) where the experts run here */
            int routed = 0;
            if (ok && dl && n <= VKC_DMOE_ROWS) {
                VkcInk2Router rp = {n, D, ch->dm.K, (int)ch->o_post[i], (int)ch->o_rb[i], (i - ch->dm.lo) * ch->dm.cap * ch->dm.K, c->eps,
                                    1.f, c->route_scale * l->rgs};
                routed = vkc_ink2_router(ch->hq, ch->prm, ch->t_router[i], ch->nq, ch->lg, ch->dm.rid, ch->dm.rwt, &rp);
            }
            ch->dm.pre = routed;
            ok = ok && (routed || (ink2c_norm(ch->hq, ch->prm, ch->o_post[i], ch->nq, n, D, c->eps) &&
                                       vkc_matmul(ch->t_router[i], ch->nq, 0, ch->lg, 0, n)));
            if (dl) {   /* Inkling-2's routing and SiTU-GLU experts here (moe_ex's), and on */
                VkcRoute rp = {.kind = 1, .b_off = (int)ch->o_rb[i], .has_bias = 1, .n_group = 1, .topk_group = 1, .norm = 1,
                               .temp = 1.f, .scale = c->route_scale * l->rgs, .norm_eps = 0.f};
                VkcMoe mp = {.D = D, .I = c->moe_inter, .act = 1, .a = c->gate_cap, .b = c->up_cap, .blocks = m->gx != 0};
                ok = ok && vkc_dmoe_layer(&ch->dm, i, n, ch->lg, ch->prm, ch->nq, &rp, &mp);
                if (ok) { dq[2 * ndq] = i; dq[2 * ndq + 1] = v; ndq++; }
                pending = 1; pi = i; pv = v; prev_dev = 1;
                if (ok && st + 1 < steps) ok = vkc_layer_recorded(&sent);   /* the device starts on these layers */
                continue;
            }
            ok = ok && vkc_copy(ch->lgd, 0, ch->lg, 0, (size_t)n * E) && vkc_copy(ch->h2d, 0, ch->nq, 0, (size_t)n * D);
            double t0 = now_s();
            ok = ok && vkc_submit(0);
            if (ok) vkt_stream_prefetch(i, n);
            ok = ok && vkc_finish();
            m->t_attn += now_s() - t0;
            if (!ok) break;
            for (int k = 0; k < ndq; k++) ink2c_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb);
            ndq = 0;
            ink2c_kv_wait(v);
            ink2c_kv_down(ch, m, v, n, pb, (const float *)vkc_ptr(ch->kvd), (size_t)ch->rows * ch->kvo_max);
            double t1 = now_s();
            moe_ex(m, l, i, (float *)vkc_ptr(ch->h2d), n, ch->host_routed, (const float *)vkc_ptr(ch->lgd), NULL);
            memcpy(vkc_ptr(ch->routed), ch->host_routed, (size_t)n * D * sizeof(float));
            ch->host_ms += (now_s() - t1) * 1e3;
            ok = vkc_begin();
            if (ok && dmoe) ok = vkc_dmoe_upload(&ch->dm);   /* the host's step ran the tier: the table again */
            pending = 1; pi = i; pv = v; prev_dev = 0;
        }
        if (ok && pending) ok = ink2c_join(ch, m, pi, pv, n, prev_dev ? ch->dm.y : ch->routed);
        if (ok && g_ink2mc) ok = ink2mc_capture(m, steps, ch->x, n);
        /* the output's mix of the block states and the last stream: the rows the final norm reads */
        ok = ok && ink2c_mix(ch, ch->x, B, ch->o_outq, ch->hq, n, D);
        if (ok && g_ink2mc) ok = ink2mc_capture(m, steps + 1, ch->hq, n) && ink2mc_commit(m, n);
        if (ok && want_x) ok = vkc_copy(ch->xd, 0, ch->hq, 0, (size_t)n * D);
        int last = c0 + n == S;
        if (ok && last) {   /* the last row's head; a verify's: every row's, each as a decode step's */
            const int hr = ch->vrows ? n : 1;
            VkcSconv dv = {2, 0, 0, 0, 0, 0, 0, 0, hr * D, c->mup};
            VkcNorm fp = {hr, D, 1, (n - hr) * D, D, D, 0, D, D, (int)ch->o_final, 0, 0, c->eps, 1.f};
            ok = vkc_norm(ch->hq, ch->prm, ch->fin, &fp) && vkc_sconv(ch->fin, NULL, NULL, &dv) &&
                 vkc_matmul(ch->t_lm, ch->fin, 0, ch->outd, 0, hr);
        }
        double t0 = now_s();
        ok = ok && vkc_submit(1);
        m->t_attn += now_s() - t0;
        if (!ok) goto lost;
        for (int k = 0; k < ndq; k++) ink2c_dmoe_done(ch, m, dq[2 * k], dq[2 * k + 1], n, pb);
        ndq = 0;
        /* the convolution states stay on the device until the host reads them (ink2c_sync_cs): their 3.66 MiB a step
         * (Inkling-2-Mini) copied down and into m->cs took 0.19 ms of the host's and a copy of the device's a token */
        ch->cs_where = INK2C_DEV; ch->host_zero = 0;
        if (want_x) memcpy(xfin + (size_t)c0 * D, vkc_ptr(ch->xd), (size_t)n * D * sizeof(float));
        if (last && ch->vrows) {
            memcpy(ch->vlog, vkc_ptr(ch->outd), (size_t)n * c->unpad_vocab * sizeof(float));
            ink2_head_post(c, ch->vlog, (int64_t)n * c->unpad_vocab);
            memcpy(logit, ch->vlog + (size_t)(n - 1) * c->unpad_vocab, (size_t)c->unpad_vocab * sizeof(float));
        } else if (last) {
            memcpy(logit, vkc_ptr(ch->outd), (size_t)c->unpad_vocab * sizeof(float));
            ink2_head_post(c, logit, c->unpad_vocab);
        }
    }
    if (want_x) { memcpy(xh, xfin, (size_t)S * D * sizeof(float)); free(xfin); }
    free(dq);
    vkc_relattn_part(NULL);
    ink2c_kv_wait(-1);   /* the host's rows whole when the forward is done */
    ch->forwards++;
    return 1;
lost:   /* a frame failed: the device is gone (or would not take a command); the CPU takes over */
    ink2c_kv_wait(-1);
    vkc_frame_failed("inkling2", pos_base, S);   /* the device lost only when it said so (#2793) */
    free(xfin); free(dq);
    vkc_relattn_part(NULL);
    ink2c_recover(m, pos_base);
    return 0;
}

static void ink2c_report(Model *m) {
    Ink2Chain *ch = ink2c_of(m);
    if (!ch || !ch->ok || !ch->forwards) return;
    VkcStats st; vkc_stats(&st);
    fprintf(stderr, "[VK] inkling2 chain: %llu forwards, %llu frames (%llu ops, %llu matmuls, %llu tiled GEMM), "
                    "%.1f ms waiting for the device, %.1f ms of routed experts on the host, %llu layer steps' experts in the frame, "
                    "%.1f MiB on the device\n",
            ch->forwards, st.frames, st.ops, st.matmuls, st.gemms, st.wait_ms, ch->host_ms, ch->dm_layers, st.dev_bytes / 1048576.0);
    vkc_prof_print();
}

/* COLI_VK_CHAIN for Inkling-2, decided after the tier as for Inkling (inkc_start). */
static void ink2c_start(Model *m) {
    g_vk_chain = g_ink2c_want ? coli_vk_chain_decide("inkling2", vkt_ready(), INKLING_CHAIN_IGPU) : 0;
    if (g_vk_chain && g_ink_mux_slots > 1) {
        g_vk_chain = 0;
        fprintf(stderr, "[VK] inkling2: KV_SLOTS=%d: the dense chain is off (it keeps one conversation's state on the device); "
                        "the expert tier runs every conversation's experts\n", g_ink_mux_slots);
    }
    if (g_vk_chain && !ink2c_geometry_ok(m, 1)) g_vk_chain = 0;
    if (g_vk_chain && !vkc_init()) g_vk_chain = 0;
    if (g_vk_chain) atexit(vkc_shutdown_all);
}
