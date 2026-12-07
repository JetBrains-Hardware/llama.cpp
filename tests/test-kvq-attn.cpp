// two-tier attention op (ggml_kvq_attn): equivalence with decode-then-attend on the CPU and, if present, the GPU
// (the micro-benchmark is tools/kvq-eval/kvq-bench.cpp)

#include "kvq-ref.h"
#include "kvq-attn-problem.h"
#include "../src/llama-kvq-pack.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); n_fail++; } } while (0)

// decoded coarse rows and precise rows as the op sees them, plain attention in double
struct kvq_reference {
    std::vector<float> kd, vd;   // [G][n_coarse][D] decoded coarse K, V
    std::vector<float> attn;     // [L][H][D]
    std::vector<float> lse;       // [L][H], excluding output padding
    std::vector<float> score;    // [L][G][n_coarse]
};

static void reference(const kvq_problem & P, kvq_reference & R) {
    const int D = P.head_dim, H = P.n_head(), n_kv = P.n_kv();
    R.attn.assign((size_t) P.L*H*D, 0.0f);
    R.lse.assign((size_t) P.L*H, -INFINITY);
    R.score.assign((size_t) P.L*P.G*P.n_coarse, 0.0f);

    std::vector<float> kt((size_t) P.G*P.n_tail*D), vt((size_t) P.G*P.n_tail*D);
    for (int r = 0; r < P.n_tail; ++r) {
        for (int g = 0; g < P.G; ++g) {
            dequantize_row(P.type_tail, P.k.data() + ((size_t) r*P.G + g)*row_size(P.type_tail, D), kt.data() + ((size_t) g*P.n_tail + r)*D, D);
            dequantize_row(P.type_tail, P.v.data() + ((size_t) r*P.G + g)*row_size(P.type_tail, D), vt.data() + ((size_t) g*P.n_tail + r)*D, D);
        }
    }

    auto mask_at = [&](int row, int l) -> double {
        return P.has_mask ? ggml_fp16_to_fp32(P.mask[(size_t) l*n_kv + row]) : 0.0;
    };
    auto dot = [D](const float * a, const float * b) {
        double s = 0.0;
        for (int i = 0; i < D; ++i) {
            s += (double) a[i]*b[i];
        }
        return s;
    };

    std::vector<float> kr(D), vr(D);
    for (int l = 0; l < P.L; ++l) {
        for (int h = 0; h < H; ++h) {
            const int g = h / P.n_rep;
            const float * qv = P.q.data() + ((size_t) l*H + h)*D;

            // keys in order: coarse rows, resident slots, tail rows
            std::vector<double> lg;
            std::vector<std::vector<float>> vals;
            std::vector<char> res(P.n_coarse, 0);
            std::vector<double> lc(P.n_coarse);

            for (int s = 0; s < P.cap; ++s) {
                const int32_t r = P.ridx[(size_t) g*P.cap + s];
                if (r >= 0 && r < P.n_coarse) {
                    res[r] = 1;
                }
            }
            for (int j = 0; j < P.n_coarse; ++j) {
                lc[j] = P.scale*dot(qv, R.kd.data() + ((size_t) g*P.n_coarse + j)*D) + mask_at(j, l);
                if (!res[j]) {
                    lg.push_back(lc[j]);
                    vals.emplace_back(R.vd.begin() + ((size_t) g*P.n_coarse + j)*D, R.vd.begin() + ((size_t) g*P.n_coarse + j + 1)*D);
                }
            }
            for (int s = 0; s < P.cap; ++s) {
                const int32_t r = P.ridx[(size_t) g*P.cap + s];
                if (r < 0 || r >= P.n_coarse) {
                    continue;
                }
                const size_t rs = row_size(P.type_res, D);
                dequantize_row(P.type_res, P.rkv.data() + ((size_t) (0*P.G + g)*P.cap + s)*rs, kr.data(), D);
                dequantize_row(P.type_res, P.rkv.data() + ((size_t) (1*P.G + g)*P.cap + s)*rs, vr.data(), D);
                lg.push_back(P.scale*dot(qv, kr.data()) + mask_at(r, l));
                vals.push_back(vr);
            }
            std::vector<double> lt(P.n_tail);
            for (int r = 0; r < P.n_tail; ++r) {
                lt[r] = P.scale*dot(qv, kt.data() + ((size_t) g*P.n_tail + r)*D) + mask_at(P.n_coarse + r, l);
                lg.push_back(lt[r]);
                vals.emplace_back(vt.begin() + ((size_t) g*P.n_tail + r)*D, vt.begin() + ((size_t) g*P.n_tail + r + 1)*D);
            }

            double mx = -INFINITY;
            for (double x : lg) {
                mx = std::max(mx, x);
            }
            if (mx > -INFINITY) {
                double z = 0.0;
                std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < lg.size(); ++i) {
                    const double w = std::exp(lg[i] - mx);
                    z += w;
                    for (int d = 0; d < D; ++d) {
                        acc[d] += w*vals[i][d];
                    }
                }
                R.lse[(size_t) l*H + h] = (float) (mx + std::log(z));
                for (int d = 0; d < D; ++d) {
                    R.attn[((size_t) l*H + h)*D + d] = (float) (acc[d]/z);
                }
            }

            // score: coarse logits of all coarse rows and the tail
            double ms = -INFINITY;
            for (double x : lc) {
                ms = std::max(ms, x);
            }
            for (double x : lt) {
                ms = std::max(ms, x);
            }
            if (ms > -INFINITY) {
                double z = 0.0;
                for (double x : lc) {
                    z += std::exp(x - ms);
                }
                for (double x : lt) {
                    z += std::exp(x - ms);
                }
                for (int j = 0; j < P.n_coarse; ++j) {
                    R.score[((size_t) l*P.G + g)*P.n_coarse + j] += (float) (std::exp(lc[j] - ms)/z);
                }
            }
        }
    }
}

static double nmse(const float * a, const float * b, size_t n) {
    double e = 0.0, s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        e += ((double) a[i] - b[i])*((double) a[i] - b[i]);
        s += (double) b[i]*b[i];
    }
    return s > 0.0 ? e/s : e;
}

// synthetic K/V rows with a wide spread of component scales, so that the allocation has 0-bit and 8-bit components
struct row_source {
    std::vector<float> mu, a, s; // x = mu + (z * s) a
    std::mt19937 rng;

    const int D;

    row_source(uint32_t seed, int head_dim) : rng(seed), D(head_dim) {
        std::normal_distribution<float> nd;
        mu.resize(D);
        a.resize((size_t) D*D);
        s.resize(D);
        for (auto & x : mu) {
            x = 0.3f*nd(rng);
        }
        for (auto & x : a) {
            x = nd(rng)/16.0f;
        }
        for (int c = 0; c < D; ++c) {
            s[c] = 10.0f*std::pow(1e-4f, (float) c/(D - 1));
        }
    }

    void rows(int n, float * x) {
        std::normal_distribution<float> nd;
        std::vector<float> z(D);
        for (int r = 0; r < n; ++r) {
            // per-row gain, as V rows have
            const float gr = std::exp(0.3f*nd(rng));
            for (int c = 0; c < D; ++c) {
                z[c] = nd(rng)*s[c]*gr;
            }
            for (int i = 0; i < D; ++i) {
                double v = mu[i];
                for (int c = 0; c < D; ++c) {
                    v += (double) z[c]*a[(size_t) c*D + i];
                }
                x[(size_t) r*D + i] = (float) v;
            }
        }
    }
};

struct eq_case {
    const char * name;
    int G, L, n_crow, n_chunk, n_tail, cap, n_res;
    ggml_type type_tail, type_res;
    bool masked;   // masked coarse rows
    bool boundary; // resident rows at chunk boundaries
    bool no_mask;
    int  salt = 0; // other data for the streams of test_streams
    bool no_vgain = false;
    int head_dim = default_head_dim;
};

// coarse rows from fitted codec tables, reference from kvq_ref_decode
static void build_equivalence(const eq_case & ec, kvq_problem & P, kvq_reference & R_i8, kvq_reference & R_f32) {
    const int D = ec.head_dim;
    P = kvq_problem();
    P.head_dim = D;
    P.scale = 1.0f/std::sqrt(float(D));
    P.G = ec.G;
    P.L = ec.L;
    P.n_crow = ec.n_crow;
    P.n_chunk = ec.n_chunk;
    P.n_coarse = ec.n_chunk*ec.n_crow;
    P.n_tail = ec.n_tail;
    P.cap = ec.cap;
    P.type_tail = ec.type_tail;
    P.type_res = ec.type_res;
    P.has_mask = !ec.no_mask;
    P.nwk = D*2/32;
    P.nwv = D/32;
    P.no_vgain = ec.no_vgain;

    std::mt19937 rng(1234 + ec.n_chunk*7 + ec.L*13 + ec.cap + 1000*ec.salt);
    std::normal_distribution<float> nd;

    const int H = P.n_head();
    P.q.resize((size_t) P.L*H*D);
    for (auto & x : P.q) {
        x = 1.5f*nd(rng);
    }

    std::vector<float> kx((size_t) P.G*P.n_coarse*D), vx((size_t) P.G*P.n_coarse*D);
    R_i8.kd.resize(kx.size());  R_i8.vd.resize(vx.size());
    R_f32.kd.resize(kx.size()); R_f32.vd.resize(vx.size());
    P.kc.assign((size_t) P.G*P.n_coarse*P.nwk, 0);
    P.vc.assign((size_t) P.G*P.n_coarse*P.v_words(), 0);
    P.tinv.assign((size_t) P.n_chunk*2*P.G*D*D, 0);
    P.taux.assign((size_t) P.n_chunk*2*P.G*3*D, 0.0f);

    std::vector<double> metric((size_t) D*D, 0.0);
    for (int i = 0; i < D; ++i) {
        metric[(size_t) i*D + i] = 1.0;
    }

    std::vector<row_source> srcs;
    for (int g = 0; g < P.G; ++g) {
        srcs.emplace_back(100 + 2*g + 50*ec.salt, D);
        srcs.emplace_back(101 + 2*g + 50*ec.salt, D);
    }

    int n_bits0 = 0, n_bits8 = 0;
    for (int t = 0; t < P.n_chunk; ++t) {
        for (int g = 0; g < P.G; ++g) {
            for (int kv = 0; kv < 2; ++kv) {
                float * x = (kv ? vx.data() : kx.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                srcs[2*g + kv].rows(P.n_crow, x);

                llama_kvq_table tab;
                GGML_ASSERT(kvq_ref_fit(tab, x, P.n_crow, D, metric.data(), kv ? 1.0f : 2.0f, kv == 1 && !P.no_vgain, 8));
                for (int c = 0; c < D; ++c) {
                    n_bits0 += tab.bits[c] == 0;
                    n_bits8 += tab.bits[c] == 8;
                }

                std::vector<int8_t> codes((size_t) P.n_crow*D);
                std::vector<float>  gain(P.n_crow, 1.0f);
                kvq_ref_encode(tab, x, P.n_crow, codes.data(), gain.data(), 8);

                const int nw = kv ? P.nwv : P.nwk;
                std::vector<int32_t> rows((size_t) P.n_crow*(kv ? P.v_words() : P.nwk));
                kvq_ref_pack_rows(tab, nw, codes.data(), gain.data(), P.n_crow, rows.data());
                int32_t * dstc = kv ? P.vc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*P.v_words()
                                    : P.kc.data() + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*nw;
                std::copy(rows.begin(), rows.end(), dstc);

                const int m = 2*g + kv;
                const bool v_gain = tab.is_v;
                tab.is_v = kv == 1; // inverse-table orientation is independent of the per-token gain
                llama_kvq_pack_table(tab, P.tinv.data() + ((size_t) t*2*P.G + m)*D*D, P.taux.data() + ((size_t) t*2*P.G + m)*3*D);

                tab.is_v = v_gain;

                // the gain the op reads is f16
                for (auto & gv : gain) {
                    gv = ggml_fp16_to_fp32(ggml_fp32_to_fp16(gv));
                }
                float * out32 = (kv ? R_f32.vd.data() : R_f32.kd.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                float * out8  = (kv ? R_i8.vd.data() : R_i8.kd.data()) + ((size_t) g*P.n_coarse + (size_t) t*P.n_crow)*D;
                kvq_ref_decode(tab, codes.data(), gain.data(), P.n_crow, out32, 8);
                // the op reads inv[c][:] as int8 with one scale per component
                for (int c = 0; c < D; ++c) {
                    float * row = tab.inv.data() + (size_t) c*D;
                    float   mx  = 0.0f;
                    for (int i = 0; i < D; ++i) {
                        mx = std::max(mx, std::fabs(row[i]));
                    }
                    for (int i = 0; i < D; ++i) {
                        row[i] = mx > 0.0f ? std::nearbyint(row[i]/(mx/127.0f))*(mx/127.0f) : 0.0f;
                    }
                }
                kvq_ref_decode(tab, codes.data(), gain.data(), P.n_crow, out8, 8);
            }
        }
    }
    if (P.n_chunk > 0) {
        printf("    tables: %.1f%% 0-bit, %.1f%% 8-bit components\n", 100.0*n_bits0/(P.n_chunk*P.G*2*D), 100.0*n_bits8/(P.n_chunk*P.G*2*D));
    }

    // resident slots: n_res distinct coarse rows at random slots, the others empty
    P.ridx.assign((size_t) P.G*P.cap, -1);
    const size_t rs_res = row_size(P.type_res, D);
    P.rkv.assign((size_t) 2*P.G*P.cap*rs_res, 0);
    for (int g = 0; g < P.G && P.n_coarse > 0; ++g) {
        std::vector<int32_t> rows(P.n_coarse);
        std::iota(rows.begin(), rows.end(), 0);
        std::shuffle(rows.begin(), rows.end(), rng);
        if (ec.boundary) {
            std::vector<int32_t> front;
            for (int t = 0; t < P.n_chunk; ++t) {
                if (t > 0) {
                    front.push_back(t*P.n_crow - 1);
                }
                front.push_back(t*P.n_crow);
            }
            front.push_back(P.n_coarse - 1);
            for (int32_t r : rows) {
                if (std::find(front.begin(), front.end(), r) == front.end()) {
                    front.push_back(r);
                }
            }
            rows = front;
        }
        std::vector<int32_t> slots(P.cap);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        const int n_res = std::min(ec.n_res, P.n_coarse);
        for (int i = 0; i < n_res; ++i) {
            const int s = slots[i];
            const int r = rows[i];
            P.ridx[(size_t) g*P.cap + s] = r;
            quantize_row(P.type_res, kx.data() + ((size_t) g*P.n_coarse + r)*D, P.rkv.data() + ((size_t) (0*P.G + g)*P.cap + s)*rs_res, D);
            quantize_row(P.type_res, vx.data() + ((size_t) g*P.n_coarse + r)*D, P.rkv.data() + ((size_t) (1*P.G + g)*P.cap + s)*rs_res, D);
        }
    }

    const size_t rs_tail = row_size(P.type_tail, D);
    P.k.assign((size_t) P.n_tail*P.G*rs_tail, 0);
    P.v.assign((size_t) P.n_tail*P.G*rs_tail, 0);
    std::vector<float> xr((size_t) P.n_tail*D);
    for (int g = 0; g < P.G; ++g) {
        for (int kv = 0; kv < 2; ++kv) {
            srcs[2*g + kv].rows(P.n_tail, xr.data());
            for (int r = 0; r < P.n_tail; ++r) {
                quantize_row(P.type_tail, xr.data() + (size_t) r*D, (kv ? P.v : P.k).data() + ((size_t) r*P.G + g)*rs_tail, D);
            }
        }
    }

    // causal over the tail; masked coarse rows include resident ones
    const int n_kv = P.n_kv();
    P.mask.assign((size_t) P.L*n_kv, ggml_fp32_to_fp16(0.0f));
    for (int l = 0; l < P.L; ++l) {
        for (int r = 0; r < P.n_tail; ++r) {
            if (r > P.n_tail - P.L + l) {
                P.mask[(size_t) l*n_kv + P.n_coarse + r] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
        for (int j = 0; j < P.n_coarse && ec.masked; ++j) {
            if (j % 7 == 3 || (P.cap > 0 && j == P.ridx[0])) {
                P.mask[(size_t) l*n_kv + j] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
    }

    reference(P, R_i8);
    reference(P, R_f32);
}

static bool executed(const std::vector<float> & result, ggml_backend_t be, bool required, int mode) {
    if (!result.empty()) {
        return true;
    }
    printf("    %s: KVQ mode %d unsupported\n", ggml_backend_name(be), mode);
    CHECK(!required, "%s did not execute KVQ mode %d", ggml_backend_name(be), mode);
    return false;
}

static void test_score_topk(ggml_backend_t be, const kvq_problem & P, const std::vector<float> & scores, bool required) {
    constexpr int n_top = 8;
    constexpr int n_sink = 1;
    const auto packed = run_kvq(be, P, GGML_KVQ_SCORE_TOPK, n_top, n_sink);
    if (!executed(packed, be, required, GGML_KVQ_SCORE_TOPK)) {
        return;
    }
    const int rows = P.G * P.L;
    GGML_ASSERT(packed.size() == (size_t) rows * n_top * 2);
    for (int row = 0; row < rows; ++row) {
        const float * score = scores.data() + (size_t) row * P.n_coarse;
        std::vector<float> sorted(score + n_sink, score + P.n_coarse);
        std::partial_sort(sorted.begin(), sorted.begin() + n_top, sorted.end(), std::greater<float>());
        std::vector<bool> seen(P.n_coarse, false);
        for (int i = 0; i < n_top; ++i) {
            int32_t id;
            memcpy(&id, &packed[row*n_top + i], sizeof(id));
            const bool valid = id >= n_sink && id < P.n_coarse && !seen[id];
            CHECK(valid, "%s invalid or repeated top-k index %d", ggml_backend_name(be), id);
            if (valid) {
                seen[id] = true;
                const float value = packed[(rows + row)*n_top + i];
                CHECK(std::abs(value - score[id]) < 1e-5f && std::abs(value - sorted[i]) < 1e-5f,
                      "%s top-k index and score disagree with unfused scoring", ggml_backend_name(be));
            }
        }
    }
}

// The exact-tail half of Inkling's two-tier attention. Positions also leave entire
// split-K partitions masked. The sink contributes to the denominator only.
static void test_tail_lse(ggml_backend_t be, bool required, bool with_sink) {
    constexpr int dim = 128, heads = 2, queries = 2, keys = 513, extent = 2, window = 3;
    const ggml_init_params ip = { 12*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, queries, heads);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, dim, keys);
    ggml_tensor * v = ggml_dup_tensor(ctx, k);
    ggml_tensor * rt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, extent + 1, heads, queries);
    ggml_tensor * kp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, keys);
    ggml_tensor * qp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, queries);
    ggml_tensor * sink = with_sink ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads) : nullptr;
    ggml_tensor * out = ggml_flash_attn_ext_lse(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_rel_bias(out, rt, kp, qp);
    ggml_flash_attn_ext_set_pos_window(out, window);
    ggml_flash_attn_ext_add_sinks(out, sink);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (!ggml_backend_supports_op(be, out)) {
        printf("    %s: windowed relative flash attention with LSE unsupported\n", ggml_backend_name(be));
        CHECK(!required, "%s did not execute flash attention with relative bias and LSE", ggml_backend_name(be));
        ggml_free(ctx);
        return;
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);
    ggml_backend_buffer_clear(buf, 0); // zero Q and K make every visible logit equal its relative bias
    std::vector<int32_t> kpos(keys, INT32_MAX);
    const int32_t qpos[queries] = {9, 13};
    const int active[] = {0, 128, 256, 512};
    const float biases[] = {1, 2, 3,  3, 2, 1,  -0.4f, 0.2f, 0.6f,  0.7f, -0.3f, 0.1f};
    const float sinks[heads] = {-0.75f, 1.25f};
    std::vector<float> values(keys, 0.0f);
    std::vector<uint8_t> packed(ggml_nbytes(v), 0);
    for (int i = 0; i < 4; ++i) {
        kpos[active[i]] = 10 + i;
        std::vector<float> row(dim, float(i + 1));
        uint8_t * dst = packed.data() + active[i]*v->nb[1];
        quantize_row(v->type, row.data(), dst, dim);
        dequantize_row(v->type, dst, row.data(), dim);
        values[active[i]] = row[0];
    }
    ggml_backend_tensor_set(v, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(kp, kpos.data(), 0, ggml_nbytes(kp));
    ggml_backend_tensor_set(qp, qpos, 0, sizeof(qpos));
    ggml_backend_tensor_set(rt, biases, 0, sizeof(biases));
    if (with_sink) {
        ggml_backend_tensor_set(sink, sinks, 0, sizeof(sinks));
    }
    GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    for (int iq = 0; iq < queries; ++iq) {
        for (int h = 0; h < heads; ++h) {
            const int idx = iq*heads + h;
            double sum = with_sink ? std::exp(double(sinks[h])) : 0.0, weighted = 0.0;
            for (int r : active) {
                const int distance = qpos[iq] - kpos[r];
                if (distance >= 0 && distance < window) {
                    const double w = std::exp(double(biases[idx*(extent + 1) + std::min(distance, extent)]));
                    sum += w;
                    weighted += w*values[r];
                }
            }
            const double expected = sum > 0 ? weighted/sum : 0.0;
            const float * row = result.data() + idx*dim;
            CHECK(std::all_of(row, row + dim, [expected](float x) { return std::abs(x - expected) < 2e-3; }),
                  "%s tail[q=%d,h=%d,sink=%d] expected %g, got %g", ggml_backend_name(be), iq, h, with_sink, expected, row[0]);
            const float got = result[dim*heads*queries + idx];
            const double lse = sum > 0 ? std::log(sum) : -INFINITY;
            CHECK(got == lse || std::abs(got - lse) < 2e-4,
                  "%s tail LSE[q=%d,h=%d,sink=%d] expected %g, got %g", ggml_backend_name(be), iq, h, with_sink, lse, got);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// Inkling attends to older prefill tiles without a mask, sink, or relative table.
// Two distinct logits per query give an analytic LSE and output even when the
// backend splits K. The shared allocation has the precise layout of get_scr().
static void test_scratch_lse(ggml_backend_t be, bool required, int queries, bool shared_kv, bool use_mask = false, bool with_sink = false) {
    constexpr int dim = 128, groups = 8, heads = 24, keys = 256;
    const ggml_init_params ip = { 12*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, queries);
    ggml_tensor * kv_store = shared_kv ? ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, dim, 2, keys, groups) : nullptr;
    ggml_tensor * k;
    ggml_tensor * v;
    if (kv_store) {
        // Within each head, each Q8 key row is followed immediately by its value.
        const size_t row_bytes = kv_store->nb[1];
        GGML_ASSERT(row_bytes == 136);
        k = ggml_view_4d(ctx, kv_store, dim, groups, keys, 1, kv_store->nb[3], kv_store->nb[2], kv_store->nb[3]*groups, 0);
        v = ggml_view_4d(ctx, kv_store, dim, groups, keys, 1, k->nb[1], k->nb[2], k->nb[3], row_bytes);
    } else {
        k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, dim, groups, keys);
        v = ggml_dup_tensor(ctx, k);
    }
    ggml_tensor * m = use_mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, queries) : nullptr;
    ggml_tensor * s = with_sink ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads) : nullptr;
    ggml_tensor * out = ggml_flash_attn_ext_lse(ctx, ggml_permute(ctx, q, 0, 2, 1, 3),
            ggml_permute(ctx, k, 0, 2, 1, 3), ggml_permute(ctx, v, 0, 2, 1, 3), m, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, s);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (!ggml_backend_supports_op(be, out)) {
        CHECK(!required, "%s did not execute plain scratch flash attention with LSE", ggml_backend_name(be));
        ggml_free(ctx);
        return;
    }
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    GGML_ASSERT(buf);
    std::vector<uint8_t> pk(ggml_nbytes(kv_store ? kv_store : k)), pv(kv_store ? 0 : ggml_nbytes(v));
    uint8_t * packed_v = kv_store ? pk.data() + v->view_offs : pv.data();
    std::vector<float> query(ggml_nelements(q), 0);
    double kv[groups][2], vv[groups][2];
    for (int i = 0; i < queries*heads; ++i) {
        query[i*dim] = float((i % 9) - 4)*0.25f;
    }
    for (int row = 0; row < keys; ++row) {
        const int parity = row % 2;
        for (int g = 0; g < groups; ++g) {
            std::vector<float> kr(dim, 0), vr(dim, (1 + g)*(parity ? -0.25f : 0.375f));
            kr[0] = (1 + g)*(parity ? -0.125f : 0.25f);
            const size_t off = row*k->nb[2] + g*k->nb[1];
            quantize_row(k->type, kr.data(), pk.data() + off, dim);
            quantize_row(v->type, vr.data(), packed_v + off, dim);
            dequantize_row(k->type, pk.data() + off, kr.data(), dim);
            dequantize_row(v->type, packed_v + off, vr.data(), dim);
            kv[g][parity] = kr[0];
            vv[g][parity] = vr[0];
        }
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(kv_store ? kv_store : k, pk.data(), 0, pk.size());
    if (!kv_store) {
        ggml_backend_tensor_set(v, pv.data(), 0, pv.size());
    }
    if (m) {
        std::vector<ggml_fp16_t> mask(keys*queries, ggml_fp32_to_fp16(0));
        // All of query 0 and the first half of query 1 are masked.
        std::fill_n(mask.begin(), keys + keys/2, ggml_fp32_to_fp16(-INFINITY));
        ggml_backend_tensor_set(m, mask.data(), 0, ggml_nbytes(m));
    }
    std::vector<float> sinks(heads);
    if (s) {
        for (int h = 0; h < heads; ++h) {
            sinks[h] = 0.125f*(h - heads/2);
        }
        ggml_backend_tensor_set(s, sinks.data(), 0, ggml_nbytes(s));
    }
    GGML_ASSERT(ggml_backend_graph_compute(be, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    double max_out_error = 0.0, max_lse_error = 0.0;
    for (int i = 0; i < queries*heads; ++i) {
        const int h = i % heads, iq = i / heads, g = h/(heads/groups);
        const int visible = use_mask && iq == 0 ? 0 : use_mask && iq == 1 ? keys/2 : keys;
        const double a = std::exp(query[i*dim]*kv[g][0]), b = std::exp(query[i*dim]*kv[g][1]);
        const double z = (visible/2)*(a + b) + (with_sink ? std::exp(double(sinks[h])) : 0.0);
        const double expected = z > 0 ? (visible/2)*(a*vv[g][0] + b*vv[g][1])/z : 0.0;
        const double lse = z > 0 ? std::log(z) : -INFINITY;
        const float measured_lse = result[dim*heads*queries + i];
        if (measured_lse != lse) {
            max_lse_error = std::isfinite(measured_lse) ? std::max(max_lse_error, std::abs(measured_lse - lse)) : INFINITY;
        }
        for (int j = 0; j < dim; ++j) {
            const float measured = result[i*dim + j];
            max_out_error = std::isfinite(measured) ? std::max(max_out_error, std::abs(measured - expected)) : INFINITY;
        }
    }
    printf("    %s scratch tile %d queries, V offset %zu, mask %d, sink %d: max output error %.2e, max LSE error %.2e\n",
           ggml_backend_name(be), queries, v->view_offs, use_mask, with_sink, max_out_error, max_lse_error);
    CHECK(max_out_error < 3e-3 && max_lse_error < 2e-3, "%s scratch tile %d queries, V offset %zu, mask %d, sink %d diverged",
          ggml_backend_name(be), queries, v->view_offs, use_mask, with_sink);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_equivalence(ggml_backend_t cpu, ggml_backend_t gpu, bool require_gpu) {
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    const eq_case cases[] = {
        // name                 G  L  C    n_chunk n_tail cap  n_res tail res masked boundary no_mask
        { "no coarse",          4, 1, 512, 0,      37,    0,   0,    Q8,  Q8, false, false, false },
        { "one tail row",       4, 1, 512, 2,      1,     64,  64,   Q8,  Q8, false, false, false },
        { "L1 partial res",     4, 1, 512, 2,      100,   256, 100,  Q8,  Q8, true,  true,  false },
        { "L4 full res",        4, 4, 512, 2,      100,   256, 256,  Q8,  Q8,  true, true,  false },
        { "L4 empty res",       4, 4, 384, 3,      70,    64,  0,    Q8,  Q8, false, false, false },
        { "L4 cap 1024",        2, 4, 640, 2,      300,   1024, 700, Q8,  Q8,  true, true,  false },
        { "Inkling coarse LSE", 2, 2, 384, 2,      0,     64,  29,   Q8,  Q8, false, true,  true, 0, true, 128 },
        { "L1 no mask",         2, 1, 512, 1,      65,    64,  64,   Q8,  Q8, false, false, true  },
        { "L5 cap 1024",        4, 5, 512, 2,      150,   1024, 600, Q8,  Q8, true,  true,  false },
        { "L7 cap 1024",        4, 7, 512, 2,      150,   1024, 600, Q8,  Q8, true,  true,  false },
        { "L8 cap 1024",        4, 8, 640, 2,      300,   1024, 900, Q8,  Q8, true,  true,  false },
    };

    for (const eq_case & ec : cases) {
        kvq_problem P;
        kvq_reference R8, R32;
        printf("  case %-18s G=%d L=%d C=%d n_chunk=%d n_tail=%d cap=%d n_res=%d tail=%s res=%s\n", ec.name, ec.G, ec.L, ec.n_crow,
            ec.n_chunk, ec.n_tail, ec.cap, ec.n_res, ggml_type_name(ec.type_tail), ggml_type_name(ec.type_res));
        build_equivalence(ec, P, R8, R32);

        const size_t na = R8.attn.size();
        const size_t ns = R8.score.size();

        for (ggml_backend_t be : { cpu, gpu }) {
            if (!be) {
                continue;
            }
            const bool is_cpu = be == cpu;
            // CPU: same int8 tables in double, only rounding differs; GPU: f16 qt and f16 weights in the mma
            const double tol_a = is_cpu ? 1e-9 : 2e-5;
            const double tol_s = is_cpu ? 1e-9 : 2e-5;

            std::vector<float> a = run_kvq(be, P, GGML_KVQ_ATTN);
            if (!executed(a, be, is_cpu || require_gpu, GGML_KVQ_ATTN)) {
                continue;
            }
            const double ea   = nmse(a.data(), R8.attn.data(), na);
            const double ea32 = nmse(a.data(), R32.attn.data(), na);
            printf("    %-5s attn  nmse %.2e (f32 tables: %.2e)", ggml_backend_name(be), ea, ea32);
            CHECK(ea < tol_a, "%s %s attn nmse %e", ec.name, ggml_backend_name(be), ea);

            const auto lse = run_kvq(be, P, GGML_KVQ_ATTN_LSE);
            if (executed(lse, be, is_cpu || require_gpu, GGML_KVQ_ATTN_LSE)) {
                CHECK(nmse(lse.data(), R8.attn.data(), na) < tol_a, "%s LSE attention", ec.name);
                for (size_t i = 0; i < R8.lse.size(); ++i) {
                    const float got = lse[na + i], want = R8.lse[i];
                    CHECK(got == want || std::abs(got - want) < (is_cpu ? 1e-4f : 0.02f),
                          "%s log-sum-exp: got %f, expected %f", ec.name, got, want);
                }
            }
            if (P.n_coarse > 0) {
                std::vector<float> s  = run_kvq(be, P, GGML_KVQ_SCORE);
                if (!executed(s, be, is_cpu || require_gpu, GGML_KVQ_SCORE)) {
                    continue;
                }
                test_score_topk(be, P, s, is_cpu || require_gpu);
                const double es  = nmse(s.data(), R8.score.data(), ns);
                printf(", score nmse %.2e", es);
                CHECK(es < tol_s, "%s %s score nmse %e", ec.name, ggml_backend_name(be), es);
            }

            // the same inputs give the same bits (no order of float atomics in the result)
            int n_diff = 0;
            const int modes[] = { GGML_KVQ_ATTN, GGML_KVQ_SCORE };
            for (int mode : modes) {
                if (mode != GGML_KVQ_ATTN && P.n_coarse == 0) {
                    continue;
                }
                const std::vector<float> r0 = run_kvq(be, P, mode);
                for (int rep = 0; rep < 8; ++rep) {
                    const std::vector<float> r = run_kvq(be, P, mode);
                    n_diff += r.size() != r0.size() || memcmp(r.data(), r0.data(), r0.size()*sizeof(float)) != 0;
                }
            }
            printf(", repeats differ %d", n_diff);
            CHECK(n_diff == 0, "%s %s: %d repeated calls differ from the first", ec.name, ggml_backend_name(be), n_diff);

            // shuffled pages in a pool with 3 spare pages: the same bits as the identity page table
            int n_page_diff = 0;
            if (P.n_coarse > 0) {
                kvq_problem Pp = P;
                Pp.n_pages = P.n_chunk + 3;
                Pp.pt.resize(P.n_chunk);
                std::vector<int32_t> pool(Pp.n_pages);
                std::iota(pool.begin(), pool.end(), 0);
                std::mt19937 prng(77 + P.n_chunk);
                std::shuffle(pool.begin(), pool.end(), prng);
                std::copy(pool.begin(), pool.begin() + P.n_chunk, Pp.pt.begin());
                for (int mode : modes) {
                    const std::vector<float> r0 = run_kvq(be, P, mode);
                    const std::vector<float> r  = run_kvq(be, Pp, mode);
                    n_page_diff += r.size() != r0.size() || memcmp(r.data(), r0.data(), r0.size()*sizeof(float)) != 0;
                }
            }
            printf(", shuffled pages differ %d", n_page_diff);
            CHECK(n_page_diff == 0, "%s %s: the shuffled page table gives other bits", ec.name, ggml_backend_name(be));
            printf("\n");
        }
    }
}

// one call with n_stream streams against n_stream single-stream calls on the same data: the same bits per stream
// (a stream reads only its own rows and its arithmetic only depends on its own numbers), CPU and GPU
static void test_streams(ggml_backend_t cpu, ggml_backend_t gpu, bool require_gpu) {
    const ggml_type Q8 = GGML_TYPE_Q8_0;
    struct sc {
        const char * name;
        int G, L, C, n_tail, cap;
        std::vector<int> n_chunk, n_res; // per stream
    };
    const sc cases[] = {
        { "S2 L1",    2, 1, 512, 100, 256,  { 3, 2 },       { 100, 40 } },
        { "S2 L4",    4, 4, 512, 100, 256,  { 2, 3 },       { 256, 0 } },
        { "S4 L1",    2, 1, 512, 70,  1024, { 3, 1, 2, 3 }, { 300, 0, 700, 50 } },
        { "S4 L4",    4, 4, 384, 70,  1024, { 2, 3, 1, 2 }, { 100, 600, 384, 7 } },
        { "S4 L8",    4, 8, 640, 150, 1024, { 1, 2, 2, 1 }, { 900, 5, 0, 640 } },
        { "S3 L8 ring", 4, 8, 512, 33, 256, { 2, 2, 1 },    { 256, 100, 64 } },
    };
    for (const sc & c : cases) {
        const int S = (int) c.n_chunk.size();
        std::vector<kvq_problem> Ps(S);
        for (int s = 0; s < S; ++s) {
            kvq_reference R8, R32;
            eq_case ec = { "", c.G, c.L, c.C, c.n_chunk[s], c.n_tail, c.cap, c.n_res[s], Q8, Q8, true, true, false, s + 1 };
            build_equivalence(ec, Ps[s], R8, R32);
            // a ring shorter than the others: the tail rows beyond ring_s are masked (the free cells), the others causal
            {
                kvq_problem & P = Ps[s];
                const int ring = c.n_tail - s*(c.n_tail/6);
                for (int l = 0; l < P.L; ++l) {
                    for (int r = 0; r < P.n_tail; ++r) {
                        if (r >= ring || r > ring - P.L + l) {
                            P.mask[(size_t) l*P.n_kv() + P.n_coarse + r] = ggml_fp32_to_fp16(-INFINITY);
                        }
                    }
                }
            }
        }
        std::vector<const kvq_problem *> pp;
        for (auto & P : Ps) {
            pp.push_back(&P);
        }
        printf("  case %-12s streams %d n_chunk", c.name, S);
        for (int s = 0; s < S; ++s) {
            printf(" %d", c.n_chunk[s]);
        }
        printf("\n");

        for (ggml_backend_t be : { cpu, gpu }) {
            if (!be) {
                continue;
            }
            for (int mode : { (int) GGML_KVQ_ATTN, (int) GGML_KVQ_SCORE }) {
                const std::vector<float> r = run_kvq_streams(be, pp, mode);
                if (!executed(r, be, be == cpu || require_gpu, mode)) {
                    continue;
                }
                int n_diff = 0;
                double worst = 0.0;
                int n_coarse_max = 0;
                for (auto & P : Ps) {
                    n_coarse_max = std::max(n_coarse_max, P.n_coarse);
                }
                for (int s = 0; s < S; ++s) {
                    const kvq_problem & P = Ps[s];
                    if (mode == GGML_KVQ_SCORE && P.n_coarse == 0) {
                        continue;
                    }
                    const std::vector<float> one = run_kvq(be, P, mode);
                    if (!executed(one, be, true, mode)) {
                        continue;
                    }
                    if (mode == GGML_KVQ_ATTN) {
                        const size_t n = one.size();
                        const float * x = r.data() + s*n;
                        n_diff += memcmp(x, one.data(), n*sizeof(float)) != 0;
                        worst = std::max(worst, nmse(x, one.data(), n));
                    } else {
                        // [n_coarse_max, G, L] per stream: the rows of the stream as in the single call, the rest 0
                        for (int gl = 0; gl < P.G*P.L; ++gl) {
                            const float * x = r.data() + ((size_t) s*P.G*P.L + gl)*n_coarse_max;
                            const float * y = one.data() + (size_t) gl*P.n_coarse;
                            n_diff += memcmp(x, y, (size_t) P.n_coarse*sizeof(float)) != 0;
                            for (int j = P.n_coarse; j < n_coarse_max; ++j) {
                                n_diff += x[j] != 0.0f;
                            }
                        }
                    }
                }
                printf("    %-5s %-5s streams differ from single calls: %d (max nmse %.1e)\n", ggml_backend_name(be),
                    mode == GGML_KVQ_ATTN ? "attn" : "score", n_diff, worst);
                // CPU: the same double math per stream; GPU: the same kernels with the same arithmetic order
                CHECK(n_diff == 0, "%s %s %s: %d streams differ from the single-stream calls", c.name, ggml_backend_name(be),
                    mode == GGML_KVQ_ATTN ? "attn" : "score", n_diff);
            }
        }

        // CPU against GPU, all streams in one call
        if (gpu) {
            for (int mode : { (int) GGML_KVQ_ATTN, (int) GGML_KVQ_SCORE }) {
                const std::vector<float> a = run_kvq_streams(cpu, pp, mode);
                const std::vector<float> b = run_kvq_streams(gpu, pp, mode);
                if (a.size() == b.size() && !a.empty()) {
                    const double e = nmse(b.data(), a.data(), a.size());
                    printf("    gpu vs cpu %-5s nmse %.2e\n", mode == GGML_KVQ_ATTN ? "attn" : "score", e);
                    CHECK(e < 2e-5, "%s gpu vs cpu nmse %e", c.name, e);
                }
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--device") != 0)) {
        fprintf(stderr, "Usage: %s [--device NAME]\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu);
    ggml_backend_t gpu = nullptr;
    if (argc == 1) {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    } else if (strcmp(argv[2], ggml_backend_dev_name(ggml_backend_get_device(cpu))) != 0) {
        gpu = ggml_backend_init_by_name(argv[2], nullptr);
        if (!gpu) {
            fprintf(stderr, "Could not initialize requested device %s\n", argv[2]);
            ggml_backend_free(cpu);
            return 2;
        }
    }
    printf("backends: %s%s%s\n", ggml_backend_name(cpu), gpu ? ", " : "", gpu ? ggml_backend_name(gpu) : "");

    printf("equivalence with decode-then-attend (kvq_ref_decode with the int8 inverse of the op; f32 for information)\n");
    test_equivalence(cpu, gpu, argc == 3);

    printf("windowed relative flash attention with LSE and fully masked queries\n");
    for (bool with_sink : { false, true }) {
        test_tail_lse(cpu, true, with_sink);
        if (gpu) {
            test_tail_lse(gpu, argc == 3, with_sink);
        }
    }
    printf("plain scratch flash attention with LSE and interleaved Q8 KV heads\n");
    for (int queries : { 4, 128 }) {
        for (bool shared_kv : { false, true }) {
            test_scratch_lse(cpu, true, queries, shared_kv);
            if (gpu) {
                test_scratch_lse(gpu, argc == 3, queries, shared_kv);
            }
        }
    }
    for (bool with_sink : { false, true }) {
        test_scratch_lse(cpu, true, 4, false, true, with_sink);
        if (gpu) {
            test_scratch_lse(gpu, argc == 3, 4, false, true, with_sink);
        }
    }

    printf("several streams in one call against single-stream calls\n");
    test_streams(cpu, gpu, argc == 3);

    if (gpu) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);

    if (n_fail > 0) {
        printf("%d checks failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
