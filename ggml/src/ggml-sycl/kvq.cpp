#include "kvq.hpp"

#include "ggml-impl.h"

#include <algorithm>
#include <cmath>

namespace {

// Device-copyable tensor view. KVQ uses subviews with padding between heads and physical pages.
struct kvq_tensor {
    char *    data  = nullptr;
    size_t    nb[4] = {};
    int       ne[4] = {};
    ggml_type type  = GGML_TYPE_F32;

    explicit kvq_tensor(const ggml_tensor * tensor) {
        if (tensor) {
            data = static_cast<char *>(tensor->data);
            type = tensor->type;
            for (int i = 0; i < 4; ++i) {
                nb[i] = tensor->nb[i];
                ne[i] = tensor->ne[i];
            }
        }
    }

    template <class T> T * row(int r = 0, int h = 0, int s = 0) const {
        return reinterpret_cast<T *>(data + r * nb[1] + h * nb[2] + s * nb[3]);
    }

    float element(int c, int r, int h, int s) const {
        const char * base = row<char>(r, h, s);
        if (type == GGML_TYPE_Q8_0) {
            const char * block = base + (c / 32) * nb[0];
            return float(*reinterpret_cast<const sycl::half *>(block)) *
                   reinterpret_cast<const int8_t *>(block + sizeof(sycl::half))[c % 32];
        }
        return type == GGML_TYPE_F16 ? float(reinterpret_cast<const sycl::half *>(base)[c]) :
                                       reinterpret_cast<const float *>(base)[c];
    }
};

constexpr int group_width = 128;

}  // namespace

void ggml_sycl_kvq_fit_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const kvq_tensor x(dst->src[0]), params(dst->src[1]), out(dst);
    const int        mode = ggml_get_op_params_i32(dst, 0);
    const int        d = x.ne[0], n = x.ne[1], batches = x.ne[2];
    auto &           queue = *ctx.stream();

    ggml_sycl_pool_alloc<float> gain_buf(ctx.pool());
    float *                     gains = nullptr;
    if (mode != GGML_KVQ_FIT_MEAN) {
        gains = gain_buf.alloc(size_t(n) * batches);
        queue.parallel_for(sycl::nd_range<1>(size_t(n) * batches * group_width, group_width), [=](sycl::nd_item<1> it) {
            const int     task = it.get_group(0), r = task % n, b = task / n, lane = it.get_local_id(0);
            const float   den    = params.row<float>(3, b)[0];
            const float * values = x.row<float>(r, b);
            float         norm   = 0.0f;
            if (den != 0.0f) {
                for (int c = lane; c < d; c += group_width) {
                    norm += values[c] * values[c];
                }
                norm = sycl::reduce_over_group(it.get_group(), norm, sycl::plus<float>());
            }
            if (lane == 0) {
                gains[task] = den ? sycl::sqrt(norm / den) + 1e-8f : 1.0f;
            }
        });
    }
    if (mode == GGML_KVQ_FIT_CODE) {
        const int nw = out.ne[0];
        queue.submit([&](sycl::handler & h) {
            sycl::local_accessor<uint32_t, 1> words(nw, h);
            h.parallel_for(sycl::nd_range<1>(size_t(n) * batches * group_width, group_width), [=](sycl::nd_item<1> it) {
                const int task = it.get_group(0), b = task / n, r = task % n, lane = it.get_local_id(0);
                for (int w = lane; w < nw; w += group_width) {
                    words[w] = 0;
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float gain = gains[task];
                for (int c = lane; c < d; c += group_width) {
                    const int bits = params.row<float>(1, b)[c];
                    if (!bits) {
                        continue;
                    }
                    const int      off = params.row<float>(2, b)[c], half = 1 << (bits - 1);
                    const float    value = (x.row<float>(r, b)[c] / gain) / params.row<float>(0, b)[c];
                    const uint32_t code  = (int) sycl::clamp(sycl::floor(value), float(-half), float(half - 1)) + half;
                    using atomic_word =
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>;
                    atomic_word(words[off / 32]).fetch_or(code << (off % 32));
                    if (off % 32 + bits > 32) {
                        atomic_word(words[off / 32 + 1]).fetch_or(code >> (32 - off % 32));
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const bool use_gain = params.row<float>(3, b)[0] != 0.0f;
                for (int w = lane; w < nw; w += group_width) {
                    out.row<uint32_t>(r, b)[w] =
                        use_gain && w == nw - 1 ? uint32_t(sycl::bit_cast<uint16_t>(sycl::half(gain))) : words[w];
                }
            });
        });
        return;
    }
    queue.parallel_for(sycl::nd_range<1>(size_t(d) * batches * group_width, group_width), [=](sycl::nd_item<1> it) {
        const int task = it.get_group(0), c = task % d, b = task / d, lane = it.get_local_id(0);
        float     sum = 0.0f;
        for (int r = lane; r < n; r += group_width) {
            const float v = x.row<float>(r, b)[c];
            if (gains) {
                const float normalized = v / gains[b * n + r];
                sum += normalized * normalized;
            } else {
                sum += v;
            }
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (lane == 0) {
            out.row<float>(0, b)[c] = gains ? sycl::sqrt(sum / n) : sum / n;
        }
    });
}

bool ggml_sycl_kvq_flash_supported(const ggml_tensor * dst) {
    auto type_ok = [](ggml_type type) {
        return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32;
    };
    return dst->src[0]->type == GGML_TYPE_F32 && type_ok(dst->src[1]->type) && type_ok(dst->src[2]->type) &&
           dst->src[2]->ne[0] <= 512;
}

// Each group streams a slice of K/V, including row indirection and Inkling's relative-position table.
// The second pass combines unnormalized partials and writes the log partition if requested.
void ggml_sycl_kvq_flash(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const kvq_tensor q(dst->src[0]), k(dst->src[1]), v(dst->src[2]), mask(dst->src[3]);
    const kvq_tensor sink(dst->src[4]), rows(dst->src[5]), rel(dst->src[6]), kp(dst->src[7]), qp(dst->src[8]);
    const kvq_tensor out(dst);
    const int        queries = q.ne[1], heads = q.ne[2], stream = q.ne[3], d = q.ne[0], dv = v.ne[0];
    const int        columns = rows.data ? rows.ne[0] : k.ne[1];
    const float      scale = ggml_get_op_params_f32(dst, 0), bias = ggml_get_op_params_f32(dst, 1);
    const float      softcap = ggml_get_op_params_f32(dst, 2);
    const int        window  = ggml_get_op_params_i32(dst, 6);
    const bool       lse     = ggml_flash_attn_ext_get_lse(dst);
    int              power   = 1;
    while (power * 2 <= heads) {
        power *= 2;
    }
    const float                 slope0 = std::exp2(-bias / power), slope1 = std::exp2(-bias / (2 * power));
    constexpr int               tile = 32, sub = 16;
    const int                   parts      = std::max(1, std::min(32, (columns + 255) / 256));
    const size_t                query_rows = size_t(queries) * heads * stream;
    ggml_sycl_pool_alloc<float> storage(ctx.pool(), query_rows * parts * (dv + 2));
    float *                     partial = storage.get();
    auto &                      queue   = *ctx.stream();
    queue.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> scores(tile, h);
        h.parallel_for(
            sycl::nd_range<1>(query_rows * parts * group_width, group_width),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(sub)]] {
                const int    lane  = it.get_local_id(0);
                const size_t block = it.get_group(0);
                const int part = block % parts, head = block / parts % heads, token = block / (parts * heads) % queries;
                const int s = block / (parts * heads * queries), kg = head / (heads / k.ne[2]),
                          vg          = head / (heads / v.ne[2]);
                const int          ks = s / (stream / k.ne[3]), vs = s / (stream / v.ne[3]);
                const int          region_begin = (int64_t(columns) * part / parts);
                const int          region_end   = (int64_t(columns) * (part + 1) / parts);
                const float *      query        = q.row<float>(token, head, s);
                const sycl::half * additive =
                    mask.data ? mask.row<sycl::half>(token, head % mask.ne[2], s % mask.ne[3]) : nullptr;
                const float     slope    = bias > 0 ? sycl::pow(head < power ? slope0 : slope1,
                                                         float(head < power ? head + 1 : 2 * (head - power) + 1)) :
                                                      1.0f;
                const int32_t * selected = rows.data ? rows.row<int32_t>(s) : nullptr;
                float           maximum = -INFINITY, total = 0.0f, value[4] = {};
                auto            sg = it.get_sub_group();
                for (int first = region_begin; first < region_end; first += tile) {
                    for (int j = lane / sub; j < tile; j += group_width / sub) {
                        const int col    = first + j;
                        int       row    = col;
                        float     offset = 0.0f;
                        if (col < region_end) {
                            if (selected) {
                                row = selected[col];
                            }
                            if (additive) {
                                offset = slope * float(additive[col]);
                            }
                            if (rel.data) {
                                const int64_t dist = int64_t(qp.row<int32_t>(s)[token]) - kp.row<int32_t>(s)[col];
                                if (window > 0 && (dist < 0 || dist >= window)) {
                                    offset = -INFINITY;
                                } else {
                                    const int ri = dist >= 0 && dist < rel.ne[0] - 1 ? int(dist) : rel.ne[0] - 1;
                                    offset += rel.row<float>(head, token, s)[ri];
                                }
                            }
                        }
                        float      dot   = 0.0f;
                        const bool valid = col < region_end && row >= 0 && row < k.ne[1] && offset != -INFINITY;
                        if (valid) {
                            for (int c = lane % sub; c < d; c += sub) {
                                dot += query[c] * k.element(c, row, kg, ks);
                            }
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        if (lane % sub == 0) {
                            scores[j] =
                                valid ? (softcap != 0 ? softcap * sycl::tanh(dot / softcap) : dot) + offset : -INFINITY;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const float score = lane < tile ? scores[lane] : -INFINITY;
                    float       next  = sycl::reduce_over_group(it.get_group(), score, sycl::maximum<float>());
                    next              = sycl::fmax(next, maximum);
                    const float keep  = maximum == -INFINITY ? 0.0f : sycl::exp(maximum - next);
                    const float w     = score == -INFINITY ? 0.0f : sycl::exp(score - next);
                    const float sum   = sycl::reduce_over_group(it.get_group(), w, sycl::plus<float>());
                    if (lane < tile) {
                        scores[lane] = w;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int c = lane; c < dv; c += group_width) {
                        float z = keep * value[c / group_width];
                        for (int j = 0; j < tile && first + j < region_end; ++j) {
                            if (scores[j] != 0.0f) {
                                const int row = selected ? selected[first + j] : first + j;
                                z += scores[j] * v.element(c, row, vg, vs);
                            }
                        }
                        value[c / group_width] = z;
                    }
                    maximum = next;
                    total   = total * keep + sum;
                    it.barrier(sycl::access::fence_space::local_space);
                }
                float * result = partial + block * (dv + 2);
                for (int c = lane; c < dv; c += group_width) {
                    result[c] = value[c / group_width];
                }
                if (!lane) {
                    result[dv]     = maximum;
                    result[dv + 1] = total;
                }
            });
    });
    queue.parallel_for(sycl::nd_range<1>(query_rows * group_width, group_width), [=](sycl::nd_item<1> it) {
        const size_t idx  = it.get_group(0);
        const int    head = idx % heads, token = idx / heads % queries, s = idx / (heads * queries),
                  lane           = it.get_local_id(0);
        const float * base       = partial + idx * parts * (dv + 2);
        const float   sink_logit = sink.data ? sink.row<float>()[head] : -INFINITY;
        float         maximum    = sink_logit;
        for (int p = 0; p < parts; ++p) {
            maximum = sycl::fmax(maximum, base[p * (dv + 2) + dv]);
        }
        float total = sink_logit == -INFINITY ? 0.0f : sycl::exp(sink_logit - maximum), result[4] = {};
        for (int p = 0; p < parts; ++p) {
            const float * part = base + p * (dv + 2);
            if (part[dv + 1] == 0.0f) {
                continue;
            }
            const float weight = sycl::exp(part[dv] - maximum);
            total += weight * part[dv + 1];
            for (int c = lane; c < dv; c += group_width) {
                result[c / group_width] += weight * part[c];
            }
        }
        for (int c = lane; c < dv; c += group_width) {
            out.row<float>(head, token, s)[c] = total > 0.0f ? result[c / group_width] / total : 0.0f;
        }
        if (lse && !lane) {
            out.row<float>(0, queries, s)[head + token * heads] = total > 0.0f ? maximum + sycl::log(total) : -INFINITY;
        }
    });
}

namespace {

float kvq_code_value(const uint32_t * row, int offset, int bits) {
    const int index = offset / 32, shift = offset % 32;
    uint32_t  field = row[index] >> shift;
    if (shift + bits > 32) {
        field |= row[index + 1] << (32 - shift);
    }
    return float(int(field & ((1u << bits) - 1)) - (1 << (bits - 1))) + 0.5f;
}

// Merge ordered runs in parallel. Sorting (score descending, row ascending) makes ties reproducible.
void kvq_topk(ggml_backend_sycl_context & ctx,
              const float *               scores,
              int                         n,
              int                         groups,
              int                         sink,
              int                         top,
              int32_t *                   ids,
              float *                     values) {
    const int                 count = n - sink;
    const size_t              size  = size_t(count) * groups;
    ggml_sycl_pool_alloc<int> first(ctx.pool(), size), second(ctx.pool(), size);
    int *                     in = first.get(), *next = second.get();
    auto &                    queue = *ctx.stream();
    queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) { in[i[0]] = i[0] % count + sink; });
    for (int width = 1; width < count; width *= 2) {
        queue.parallel_for(sycl::range<1>(size), [=](sycl::id<1> i) {
            const int     pos = i[0] % count, g = i[0] / count, start = pos / (2 * width) * (2 * width);
            const int     mid = sycl::min(start + width, count), end = sycl::min(mid + width, count);
            const int *   row   = in + size_t(g) * count;
            const float * value = scores + size_t(g) * n;
            const int     id    = row[pos];
            const int     other = pos < mid ? mid : start, limit = pos < mid ? end : mid;
            int           lo = other, hi = limit;
            while (lo < hi) {
                const int j = (lo + hi) / 2, other_id = row[j];
                if (value[other_id] > value[id] || (value[other_id] == value[id] && other_id < id)) {
                    lo = j + 1;
                } else {
                    hi = j;
                }
            }
            const int rank                         = (pos < mid ? pos - start : pos - mid) + lo - other;
            next[size_t(g) * count + start + rank] = id;
        });
        std::swap(in, next);
    }
    queue.parallel_for(sycl::range<1>(size_t(groups) * top), [=](sycl::id<1> i) {
        const int g = i[0] / top, j = i[0] % top, id = in[size_t(g) * count + j];
        ids[i[0]]    = id;
        values[i[0]] = scores[size_t(g) * n + id];
    });
}

}  // namespace

void ggml_sycl_kvq_attention(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const kvq_tensor q(dst->src[0]), kc(dst->src[1]), vc(dst->src[2]), tab(dst->src[3]);
    const kvq_tensor k(dst->src[4]), v(dst->src[5]), precise(dst->src[6]), ids(dst->src[7]);
    const kvq_tensor mask(dst->src[8]), pages(dst->src[9]), out(dst);
    const int        flags = ggml_get_op_params_i32(dst, 2), mode = flags & ~GGML_KVQ_NO_VGAIN;
    const bool       attn = mode == GGML_KVQ_ATTN || mode == GGML_KVQ_ATTN_LSE;
    const bool       lse = mode == GGML_KVQ_ATTN_LSE, topk = mode == GGML_KVQ_SCORE_TOPK;
    const bool       vgain = !(flags & GGML_KVQ_NO_VGAIN);
    const int        d = q.ne[0], heads = q.ne[1], tokens = q.ne[2], streams = q.ne[3];
    const int        groups = k.data ? k.ne[2] : kc.ne[2], rep = heads / groups;
    const int        tail = k.ne[1], cap = precise.ne[1], chunk_size = ggml_get_op_params_i32(dst, 1);
    const int        n_top     = ggml_get_op_params_i32(dst, 5 + GGML_KVQ_MAX_STREAM);
    const int        n_sink    = ggml_get_op_params_i32(dst, 6 + GGML_KVQ_MAX_STREAM);
    const float      scale     = ggml_get_op_params_f32(dst, 0);
    const bool       tail_mask = mask.data && tail > 0 && mask.ne[0] == tail;
    auto &           queue     = *ctx.stream();
    for (int s = 0; s < streams; ++s) {
        const int                   coarse = kc.data ? ggml_get_op_params_i32(dst, 5 + s) : 0;
        const int                   chunks = coarse ? (coarse + chunk_size - 1) / chunk_size : 0;
        const int                   total = coarse + cap + tail, tables = attn ? 2 : 1;
        // The SYCL VMM pool releases allocations in reverse order.
        ggml_sycl_pool_alloc<float> weights_buf(ctx.pool(), size_t(heads) * std::max(total, 1));
        ggml_sycl_pool_alloc<int>   fields_buf(ctx.pool());
        ggml_sycl_pool_alloc<float> qt_buf(ctx.pool()), vbuf(ctx.pool());
        ggml_sycl_pool_alloc<int>   resident_buf(ctx.pool());
        ggml_sycl_pool_alloc<float> scores_buf(ctx.pool());
        float *weights = weights_buf.get(), *rotated = nullptr, *mixed = nullptr, *scores = nullptr;
        int *  offsets = nullptr, *resident = nullptr;
        if (chunks) {
            offsets = fields_buf.alloc(size_t(chunks) * groups * tables * d);
            rotated = qt_buf.alloc(size_t(chunks) * heads * (d + 1));
            if (attn) {
                mixed = vbuf.alloc(size_t(chunks) * heads * (d + 1));
            }
            queue.parallel_for(sycl::nd_range<1>(size_t(chunks) * groups * tables * d, d), [=](sycl::nd_item<1> it) {
                const int     row = it.get_group(0), c = it.get_local_id(0);
                const int     g = row / tables % groups, side = row % tables, t = row / (groups * tables);
                const int     page = pages.row<int32_t>(s)[t];
                const char *  lut  = tab.row<char>(2 * g + side, page);
                const float * bits = reinterpret_cast<const float *>(lut + d * d) + 2 * d;
                offsets[size_t(row) * d + c] =
                    sycl::exclusive_scan_over_group(it.get_group(), int(bits[c]), sycl::plus<int>());
            });
        }
        if (coarse && cap) {
            resident = resident_buf.alloc(size_t(coarse) * groups);
            queue.fill(resident, 0, size_t(coarse) * groups);
            queue.parallel_for(sycl::range<1>(size_t(cap) * groups), [=](sycl::id<1> i) {
                const int g = i[0] / cap, id = ids.row<int32_t>(g, s)[i[0] % cap];
                if (id >= 0 && id < coarse) {
                    sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>(resident[size_t(g) * coarse + id])
                        .store(1);
                }
            });
        }
        if (topk) {
            scores = scores_buf.alloc(size_t(coarse) * groups);
        }
        // Stream one query at a time so the score workspace is independent of draft depth.
        for (int l = 0; l < tokens; ++l) {
            if (chunks) {
                queue.parallel_for(sycl::range<1>(size_t(chunks) * heads * (d + 1)), [=](sycl::id<1> i) {
                    const int      c = i[0] % (d + 1), h = i[0] / (d + 1) % heads, t = i[0] / ((d + 1) * heads);
                    const int      page = pages.row<int32_t>(s)[t];
                    const int8_t * inv  = tab.row<int8_t>(2 * (h / rep), page);
                    const float *  aux = reinterpret_cast<const float *>(inv + d * d), *qry = q.row<float>(h, l, s);
                    float          dot = 0.0f;
                    if (c == d) {
                        for (int j = 0; j < d; ++j) {
                            dot += qry[j] * aux[d + j];
                        }
                    } else if (aux[2 * d + c] > 0) {
                        for (int j = 0; j < d; ++j) {
                            dot += qry[j] * inv[j * d + c];
                        }
                        dot *= aux[c];
                    }
                    rotated[i[0]] = dot;
                });
            }
            if (total) {
                constexpr int lanes = 16;
                const size_t  work  = size_t(heads) * total;
                queue.parallel_for(
                    sycl::nd_range<1>(((work + 7) / 8) * group_width, group_width),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(lanes)]] {
                        const size_t index = it.get_global_linear_id() / lanes;
                        if (index >= work) {
                            return;
                        }
                        const int lane = it.get_local_id(0) % lanes, h = index / total, j = index % total, g = h / rep;
                        float     dot = 0.0f, shift = 0.0f;
                        const float * query   = q.row<float>(h, l, s);
                        int           logical = j;
                        if (j < coarse) {
                            if (resident && resident[size_t(g) * coarse + j]) {
                                logical = -1;
                            }
                            const int        t = j / chunk_size, page = pages.row<int32_t>(s)[t];
                            const int8_t *   lut  = tab.row<int8_t>(2 * g, page);
                            const float *    bits = reinterpret_cast<const float *>(lut + d * d) + 2 * d;
                            const int *      off  = offsets + size_t(t * groups + g) * tables * d;
                            const uint32_t * row  = kc.row<uint32_t>(j % chunk_size, g, page);
                            const float *    qr   = rotated + (size_t(t) * heads + h) * (d + 1);
                            shift                 = qr[d];
                            for (int c = lane; c < d; c += lanes) {
                                if (bits[c] > 0) {
                                    dot += kvq_code_value(row, off[c], int(bits[c])) * qr[c];
                                }
                            }
                        } else if (j < coarse + cap) {
                            const int slot = j - coarse;
                            logical        = ids.row<int32_t>(g, s)[slot];
                            if (logical >= 0 && logical < coarse) {
                                for (int c = lane; c < d; c += lanes) {
                                    dot += query[c] * precise.element(c, slot, g, 2 * s);
                                }
                            } else {
                                logical = -1;
                            }
                        } else {
                            const int r = j - coarse - cap;
                            logical     = coarse + r;
                            for (int c = lane; c < d; c += lanes) {
                                dot += query[c] * k.element(c, r, g, s);
                            }
                        }
                        dot = sycl::reduce_over_group(it.get_sub_group(), dot, sycl::plus<float>());
                        if (!lane) {
                            float value = -INFINITY;
                            if (logical >= 0) {
                                value = scale * (dot + shift);
                                if (mask.data && (!tail_mask || logical >= coarse)) {
                                    value +=
                                        float(mask.row<sycl::half>(l, 0, s)[tail_mask ? logical - coarse : logical]);
                                }
                            }
                            weights[index] = value;
                        }
                    });
            }
            queue.parallel_for(sycl::nd_range<1>(size_t(heads) * group_width, group_width), [=](sycl::nd_item<1> it) {
                const int h = it.get_group(0), lane = it.get_local_id(0);
                float *   row     = weights + size_t(h) * total;
                float     maximum = -INFINITY;
                for (int j = lane; j < total; j += group_width) {
                    maximum = sycl::fmax(maximum, row[j]);
                }
                maximum   = sycl::reduce_over_group(it.get_group(), maximum, sycl::maximum<float>());
                float sum = 0.0f;
                for (int j = lane; j < total; j += group_width) {
                    const float w = row[j] == -INFINITY ? 0.0f : sycl::exp(row[j] - maximum);
                    row[j]        = w;
                    sum += w;
                }
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                if (sum > 0.0f) {
                    for (int j = lane; j < total; j += group_width) {
                        row[j] /= sum;
                    }
                }
                if (lse && !lane) {
                    out.row<float>(0, tokens, s)[h + l * heads] = sum ? maximum + sycl::log(sum) : -INFINITY;
                }
            });
            if (!attn) {
                const int stride = topk ? coarse : out.ne[0];
                float *   dest   = topk ? scores : out.row<float>(0, l, s);
                queue.parallel_for(sycl::range<1>(size_t(stride) * groups), [=](sycl::id<1> i) {
                    const int g = i[0] / stride, j = i[0] % stride;
                    float     sum = 0.0f;
                    if (j < coarse) {
                        for (int a = 0; a < rep; ++a) {
                            sum += weights[size_t(g * rep + a) * total + j];
                        }
                    }
                    dest[i[0]] = sum;
                });
                if (topk) {
                    const size_t offset = size_t(s * tokens + l) * groups * n_top;
                    kvq_topk(ctx, scores, coarse, groups, n_sink, n_top, reinterpret_cast<int32_t *>(out.data) + offset,
                             reinterpret_cast<float *>(out.data) + size_t(groups) * tokens * streams * n_top + offset);
                }
                continue;
            }
            if (chunks) {
                queue.parallel_for(
                    sycl::nd_range<1>(size_t(chunks) * heads * (d + 1) * group_width, group_width),
                    [=](sycl::nd_item<1> it) {
                        const size_t id = it.get_group(0);
                        const int    c = id % (d + 1), h = id / (d + 1) % heads, t = id / ((d + 1) * heads),
                                  lane = it.get_local_id(0), g = h / rep;
                        const int page = pages.row<int32_t>(s)[t], begin = t * chunk_size,
                                  end       = sycl::min(begin + chunk_size, coarse);
                        const int8_t * lut  = tab.row<int8_t>(2 * g + 1, page);
                        const float *  aux  = reinterpret_cast<const float *>(lut + d * d);
                        const int      bits = c == d ? 0 : int(aux[2 * d + c]);
                        const int      off  = c == d ? 0 : offsets[(size_t(t * groups + g) * tables + 1) * d + c];
                        float          sum  = 0.0f;
                        if (bits || c == d) {
                            for (int j = begin + lane; j < end; j += group_width) {
                                const float w = weights[size_t(h) * total + j];
                                if (c == d) {
                                    sum += w;
                                } else if (w != 0.0f) {
                                    const uint32_t * row = vc.row<uint32_t>(j - begin, g, page);
                                    const float      gain =
                                        vgain ? float(sycl::bit_cast<sycl::half>(uint16_t(row[vc.ne[0] - 1]))) : 1.0f;
                                    sum += w * gain * kvq_code_value(row, off, bits);
                                }
                            }
                        }
                        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                        if (!lane) {
                            mixed[id] = c == d ? sum : sum * aux[c];
                        }
                    });
            }
            queue.parallel_for(sycl::range<1>(size_t(heads) * d), [=](sycl::id<1> i) {
                const int     c = i[0] % d, h = i[0] / d, g = h / rep;
                float         sum = 0.0f;
                const float * w   = weights + size_t(h) * total;
                for (int t = 0; t < chunks; ++t) {
                    const int      page = pages.row<int32_t>(s)[t];
                    const float *  p    = mixed + (size_t(t) * heads + h) * (d + 1);
                    const int8_t * inv  = tab.row<int8_t>(2 * g + 1, page);
                    for (int j = 0; j < d; ++j) {
                        sum += p[j] * inv[j * d + c];
                    }
                    sum += p[d] * reinterpret_cast<const float *>(inv + d * d)[d + c];
                }
                for (int j = 0; j < cap; ++j) {
                    if (w[coarse + j] != 0) {
                        sum += w[coarse + j] * precise.element(c, j, g, 2 * s + 1);
                    }
                }
                for (int j = 0; j < tail; ++j) {
                    sum += w[coarse + cap + j] * v.element(c, j, g, s);
                }
                out.row<float>(h, l, s)[c] = sum;
            });
        }
    }
}
