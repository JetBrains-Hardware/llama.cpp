#include "llama-moe-cache.h"
#include "llama-moe-inkling.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-cpu-experts.h"

#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(_MSC_VER)
#include <immintrin.h>
#endif
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__) && TARGET_OS_IOS
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#elif defined(__APPLE__) && defined(__MACH__)
#    include <mach/mach.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#    include <unistd.h>
#endif

// smallest pool, in tokens worth of experts per layer group, that keeps the device lookup
#define LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS 2

bool llama_moe_cache_device_lookup_supported(ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr &&
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_map")   != nullptr &&
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_unmap") != nullptr;
}

static bool llama_moe_cache_is_mapped_file(ggml_backend_buffer_t buf) {
    return buf != nullptr && strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)), "CPU_Mapped") == 0;
}

static void llama_moe_cache_release_mapped(const void * data, size_t size) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const uintptr_t page = si.dwPageSize;
#elif defined(__unix__) || defined(__APPLE__)
    const long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t page = ps > 0 ? (uintptr_t) ps : 4096;
#endif
#if defined(_WIN32) || defined(__unix__) || defined(__APPLE__)
    const uintptr_t beg = ((uintptr_t) data + page - 1) & ~(page - 1);
    const uintptr_t end = ((uintptr_t) data + size) & ~(page - 1);
    if (end <= beg) {
        return;
    }
#    if defined(_WIN32)
    // unlocking pages that are not locked removes them from the working set;
    // under --mlock the first call only unlocks them, so a second one is needed to drop them
    if (VirtualUnlock((void *) beg, end - beg)) {
        VirtualUnlock((void *) beg, end - beg);
    }
#    else
    // MADV_DONTNEED fails on locked pages (--mlock), unlock them first
    munlock((void *) beg, end - beg);
    // a shared file mapping keeps its contents: a later access reads the file again
    madvise((void *) beg, end - beg, MADV_DONTNEED);
#    endif
#else
    GGML_UNUSED(data);
    GGML_UNUSED(size);
#endif
}

ggml_backend_buffer_t llama_moe_cache_materialize_mapped(ggml_tensor ** tensors, size_t n_tensors) {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(buft);

    std::vector<ggml_tensor *> moved;
    std::set<ggml_tensor *> seen;
    size_t size = 0;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = tensors[i];
        if (t == nullptr || t->data == nullptr || t->view_src != nullptr || !llama_moe_cache_is_mapped_file(t->buffer) || !seen.insert(t).second) {
            continue;
        }
        moved.push_back(t);
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
    }
    if (moved.empty()) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
    size_t offs = 0;
    for (ggml_tensor * t : moved) {
        uint8_t * dst = base + offs;
        memcpy(dst, t->data, ggml_nbytes(t));
        llama_moe_cache_release_mapped(t->data, ggml_nbytes(t));
        t->data   = dst;
        t->buffer = buf;
        offs += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
    }
    return buf;
}

static bool llama_moe_cache_read_u64(const std::string & path, uint64_t & res) {
    std::ifstream f(path);
    return (bool) (f >> res);
}

static uint64_t llama_moe_cache_stat(const std::string & path, const char * name) {
    std::ifstream f(path);
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == name) {
            return v;
        }
    }
    return 0;
}

uint64_t llama_moe_cache_available_memory_linux(const char * root_c) {
    const std::string root = root_c != nullptr ? root_c : "";
    uint64_t res   = UINT64_MAX;
    bool     known = false;
    {
        std::ifstream f(root + "/proc/meminfo");
        std::string key;
        uint64_t value = 0;
        std::string unit;
        while (f >> key >> value) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                res   = value*1024;
                known = true;
                break;
            }
        }
    }
    std::ifstream fc(root + "/proc/self/cgroup");
    std::string line;
    while (std::getline(fc, line)) {
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) {
            continue;
        }
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        std::string path = line.substr(b + 1);
        std::string dir_root;
        const char * f_max;
        const char * f_cur;
        const char * k_file;
        const char * k_shmem;
        const char * k_unevictable;
        if (line.compare(0, a, "0") == 0 && ctrl.empty()) {
            dir_root = root + "/sys/fs/cgroup";
            f_max = "/memory.max"; f_cur = "/memory.current"; k_file = "file"; k_shmem = "shmem"; k_unevictable = "unevictable";
        } else if (("," + ctrl + ",").find(",memory,") != std::string::npos) {
            dir_root = root + "/sys/fs/cgroup/memory";
            f_max = "/memory.limit_in_bytes"; f_cur = "/memory.usage_in_bytes"; k_file = "total_cache"; k_shmem = "total_shmem"; k_unevictable = "total_unevictable";
        } else {
            continue;
        }
        while (true) {
            const std::string dir = dir_root + (path == "/" ? "" : path);
            uint64_t lim = 0;
            uint64_t cur = 0;
            if (llama_moe_cache_read_u64(dir + f_max, lim) && lim < (UINT64_C(1) << 60) && llama_moe_cache_read_u64(dir + f_cur, cur)) {
                const uint64_t file  = llama_moe_cache_stat(dir + "/memory.stat", k_file);
                const uint64_t shmem = llama_moe_cache_stat(dir + "/memory.stat", k_shmem);
                // page cache that can be dropped: not tmpfs/shmem, and not mlock'd (counted as unevictable)
                const uint64_t cache = file > shmem ? file - shmem : 0;
                const uint64_t locked = llama_moe_cache_stat(dir + "/memory.stat", k_unevictable);
                cur -= std::min(cur, cache > locked ? cache - locked : 0);
                res   = std::min(res, lim > cur ? lim - cur : 0);
                known = true;
            }
            if (path.empty() || path == "/") {
                break;
            }
            const size_t p = path.find_last_of('/');
            path = p == 0 || p == std::string::npos ? "/" : path.substr(0, p);
        }
    }
    return known ? std::max<uint64_t>(1, res) : 0;
}

uint64_t llama_moe_cache_available_memory(void) {
#if defined(__linux__)
    return llama_moe_cache_available_memory_linux("");
#elif defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? (uint64_t) status.ullAvailPhys : 0;
#elif defined(__APPLE__) && defined(__MACH__)
    // free, inactive and purgeable pages (the CPU backend reports the total memory as free)
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    return ((uint64_t) vm.free_count + vm.inactive_count + vm.purgeable_count)*(uint64_t) vm_page_size;
#else
    return 0;
#endif
}

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens
    static constexpr int   n_decay  = 8192; // the decay of a CRF is 0 for the device from this many tokens on

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<uint32_t> pf_seen; // [n_expert] deduplication & protection for next-layer prefetch
    uint32_t pf_seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // Dedicated reserved early-prefetch slots (excluded from normal LRU eviction, O(1) swap on hit, zero eviction on wrong guess)
    int32_t n_pf_reserved = 0;
    std::vector<int32_t> pf_slots;                    // [n_pf_reserved] slot indices in [0, n_slots-1]
    std::vector<std::pair<int32_t, int32_t>> pf_held; // [n_pf_reserved] (owner_il, expert) staged, {-1,-1} if empty

    int32_t main_cap() const {
        return n_slots - n_pf_reserved;
    }

    void detach_from_list(int32_t s) {
        const int from = list_of[s];
        if (from < 0) return;
        if (prev[s] >= 0) next[prev[s]] = next[s]; else head[from] = next[s];
        if (next[s] >= 0) prev[next[s]] = prev[s]; else tail[from] = prev[s];
        prev[s] = -1;
        next[s] = -1;
        list_of[s] = -1;
    }

    void attach_tail(int32_t s, int c) {
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) next[tail[c]] = s; else head[c] = s;
        tail[c] = s;
        list_of[s] = (int8_t) c;
    }

    void reserve_pf(int32_t n_pf) {
        n_pf = std::clamp(n_pf, 0, std::max(0, n_slots / 8));
        n_pf_reserved = n_pf;
        pf_slots.resize(n_pf);
        pf_held.assign(n_pf, { -1, -1 });
        for (int32_t i = 0; i < n_pf; ++i) {
            const int32_t s = n_slots - 1 - i;
            detach_from_list(s);
            key_of[s] = -1;
            pf_slots[i] = s;
        }
    }

    // O(1) promote any confirmed prefetched miss for layer il into the main cache (swap with coldest victim -> becomes new pf_slot).
    // Wrong predictions are discarded with ZERO eviction from main cache.
    size_t promote_prefetched(int32_t il, const int32_t * ids, size_t n_ids) {
        if (n_pf_reserved == 0 || il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr) {
            return 0;
        }
        bool any_for_il = false;
        for (int32_t p = 0; p < n_pf_reserved; ++p) {
            if (pf_held[p].first == il) { any_for_il = true; break; }
        }
        if (!any_for_il) return 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] >= 0 && ids[i] < n_expert) seen[ids[i]] = seen_gen;
        }

        int32_t * slots = slot_map[il];
        size_t promoted = 0;
        for (int32_t p = 0; p < n_pf_reserved; ++p) {
            if (pf_held[p].first != il) continue;
            const int32_t e = pf_held[p].second;
            pf_held[p] = { -1, -1 };
            if (e < 0 || e >= n_expert || seen[e] != seen_gen || slots[e] < n_slots) {
                continue; // wrong prediction or already resident: discard with ZERO eviction
            }
            // Confirmed hit in reserved prefetch slot! Pick coldest victim from main LRU cache.
            int32_t vic = -1;
            double vic_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                int32_t s = head[c];
                while (s >= 0 && key_of[s] >= 0 && key_layer(key_of[s]) == il && seen[key_expert(key_of[s])] == seen_gen) {
                    s = next[s];
                }
                if (s < 0) continue;
                if (key_of[s] < 0) { vic = s; break; } // empty main slot
                const int32_t kl = key_layer(key_of[s]);
                const double score = (double) (clock[kl] - last_use[key_of[s]]) / (double) (1 << c);
                if (score > vic_score) { vic_score = score; vic = s; }
            }
            if (vic < 0) continue;
            const int32_t old_pf = pf_slots[p];
            if (key_of[vic] >= 0) {
                slot_map[key_layer(key_of[vic])][key_expert(key_of[vic])] = empty;
            } else {
                n_filled++;
            }
            detach_from_list(vic);
            key_of[vic] = -1;
            pf_slots[p] = vic; // victim slot becomes our new free prefetch slot (0 bytes copied!)

            const int32_t key = make_key(il, e);
            key_of[old_pf] = key;
            slots[e] = old_pf;
            attach_tail(old_pf, 0);
            promoted++;
        }
        return promoted;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        pf_seen.assign(n_expert, 0);
        pf_seen_gen = 0;
    }

    // clear all slot bindings when VRAM banks are temporarily evicted/reclaimed, preserving CRF frequency history
    void reset_slots() {
        key_of.assign(n_slots, -1);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        if (n_slots > 0) {
            head[0] = 0;
            tail[0] = n_slots - 1;
        }
        list_of.assign(n_slots, 0);
        n_filled = 0;
        if (n_pf_reserved > 0) {
            reserve_pf(n_pf_reserved);
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a CRF >= 1, as after use(): log2 is >= 0 and the cast is the floor
    static int class_of_crf(float x) {
        return std::min(n_class - 1, (int) std::log2(x));
    }

    int class_of(int32_t key) const {
        return class_of_crf(crf[key]);
    }

    // the decay of a CRF after d tokens
    static float decay(int64_t d) {
        return std::exp2(-d/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    // fma rounds the same on the host and on the device, a separate multiply and add may or may not be contracted
    void use(int32_t il, int32_t key) {
        crf[key]      = std::fma(crf[key], decay(clock[il] - last_use[key]), 1.0f);
        last_use[key] = clock[il];
    }

    // decay() for d < n_decay, then the least CRF of each class: the device reads them, its exp2 and log2 round differently
    static std::vector<float> device_tables() {
        std::vector<float> res(n_decay + n_class);
        for (int d = 0; d < n_decay; ++d) {
            res[d] = decay(d);
        }
        // log2 rounds up to c for some CRF below 2^c, so search for the least CRF of class c among the floats in [1, 2^n_class]
        auto bits  = [](float x)    { uint32_t u; memcpy(&u, &x, sizeof(u)); return u; };
        auto value = [](uint32_t u) { float x;    memcpy(&x, &u, sizeof(x)); return x; };
        res[n_decay] = 0.0f;
        for (int c = 1; c < n_class; ++c) {
            uint32_t lo = bits(1.0f); // class < c
            uint32_t hi = bits(std::ldexp(1.0f, n_class)); // class >= c
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo)/2;
                (class_of_crf(value(mid)) >= c ? hi : lo) = mid;
            }
            res[n_decay + c] = value(hi);
        }
        GGML_ASSERT(std::fma(std::ldexp(1.0f, n_class), decay(n_decay), 1.0f) == 1.0f);
        return res;
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    // tick: advance the clock of layer il, false for the later visits of a looped layer in the same ubatch
    template <typename F>
    bool plan(int32_t il, bool tick, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (tick) {
            clock[il] += n_tokens;
        }
        return true;
    }

    // prefetch predicted missing experts for next_il without evicting any active expert of protect_il (in seen[]==seen_gen)
    // or any already-cached predicted expert of next_il. Inserted at class 0 so false positives are evicted first.
    // pred_ids has shape [k_pred, n_tokens] (column-major: token t, rank r at t*k_pred + r).
    void plan_prefetch(int32_t next_il, int32_t protect_il, const int32_t * pred_ids, size_t n_pred,
            int32_t k_pred, size_t max_pf, int32_t min_votes, std::vector<fill> & pf_fills) {
        pf_fills.clear();
        if (next_il < 0 || next_il >= (int32_t) slot_map.size() || slot_map[next_il] == nullptr || max_pf == 0 || k_pred <= 0) {
            return;
        }
        if (++pf_seen_gen == 0) {
            std::fill(pf_seen.begin(), pf_seen.end(), 0);
            pf_seen_gen = 1;
        }
        int32_t * next_slots = slot_map[next_il];
        // Count token votes and best rank per predicted expert
        static thread_local std::vector<int32_t> votes;
        static thread_local std::vector<int32_t> best_rank;
        static thread_local std::vector<int32_t> cands;
        if ((int32_t) votes.size() < n_expert) {
            votes.assign(n_expert, 0);
            best_rank.assign(n_expert, 999);
        }
        cands.clear();
        for (size_t i = 0; i < n_pred; ++i) {
            const int32_t e = pred_ids[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            const int32_t r = (int32_t) (i % (size_t) k_pred);
            if (pf_seen[e] != pf_seen_gen) {
                pf_seen[e] = pf_seen_gen;
                votes[e] = 1;
                best_rank[e] = r;
                if (next_slots[e] >= n_slots) {
                    cands.push_back(e);
                }
            } else {
                votes[e]++;
                if (r < best_rank[e]) best_rank[e] = r;
            }
        }
        if (cands.empty()) {
            return;
        }
        // Prioritize highest vote count, then best router rank, then highest historical CRF
        std::sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
            if (votes[a] != votes[b]) return votes[a] > votes[b];
            if (best_rank[a] != best_rank[b]) return best_rank[a] < best_rank[b];
            return crf[make_key(next_il, a)] > crf[make_key(next_il, b)];
        });
        misses.clear();
        for (int32_t e : cands) {
            if (votes[e] < min_votes) {
                break;
            }
            misses.push_back(e);
            if (misses.size() >= max_pf) {
                break;
            }
        }
        if (misses.empty()) {
            return;
        }
        std::sort(misses.begin(), misses.end());
        auto is_protected = [&](int32_t key) -> bool {
            if (key < 0) return false;
            const int32_t kl = key_layer(key);
            const int32_t ke = key_expert(key);
            if (kl == protect_il && seen[ke] == seen_gen) return true;
            if (kl == next_il && pf_seen[ke] == pf_seen_gen) return true;
            return false;
        };
        for (int32_t e : misses) {
            int32_t res = -1;
            double res_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                int32_t s = -1;
                for (int32_t cur_s = head[c]; cur_s >= 0; cur_s = next[cur_s]) {
                    if (!is_protected(key_of[cur_s])) {
                        s = cur_s;
                        break;
                    }
                }
                if (s < 0) continue;
                const int32_t key = key_of[s];
                if (key < 0) {
                    res = s;
                    break;
                }
                const int64_t age = clock[key_layer(key)] - last_use[key];
                const double score = std::ldexp((double) age, -c);
                if (score > res_score) {
                    res = s;
                    res_score = score;
                }
            }
            if (res < 0) {
                break;
            }
            if (key_of[res] >= 0) {
                slot_map[key_layer(key_of[res])][key_expert(key_of[res])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(next_il, e);
            key_of[res] = key;
            next_slots[e] = res;
            move(res, 0);
            pf_fills.push_back({ e, res });
        }
    }

    // the device admits experts without use(): each cached key gets a CRF of at least 1, so class_of() and victim() see a valid key
    void load(const std::vector<int32_t> & layers, const int32_t * dev_key_of, const int32_t * dev_ref, int64_t n_tokens) {
        for (int32_t il : layers) {
            clock[il] += n_tokens;
            std::fill(slot_map[il], slot_map[il] + n_expert, empty);
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        auto append = [&](int32_t s, int c) {
            prev[s] = tail[c];
            next[s] = -1;
            if (tail[c] >= 0) {
                next[tail[c]] = s;
            } else {
                head[c] = s;
            }
            tail[c] = s;
            list_of[s] = c;
        };
        n_filled = 0;
        uniq.clear();
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t key = dev_key_of[s];
            key_of[s] = key;
            if (key < 0) {
                append(s, 0);
                continue;
            }
            const int32_t il = key_layer(key);
            GGML_ASSERT(il < (int32_t) slot_map.size() && slot_map[il] != nullptr && key_expert(key) < n_expert);
            slot_map[il][key_expert(key)] = s;
            if (dev_ref[s] != 0 || crf[key] < 1.0f) {
                use(il, key);
            }
            n_filled++;
            uniq.push_back(s);
        }
        std::stable_sort(uniq.begin(), uniq.end(), [&](int32_t a, int32_t b) {
            const bool ref_a = dev_ref[a] != 0;
            const bool ref_b = dev_ref[b] != 0;
            if (ref_a != ref_b) {
                return ref_b;
            }
            return last_use[key_of[a]] - clock[key_layer(key_of[a])] < last_use[key_of[b]] - clock[key_layer(key_of[b])];
        });
        for (int32_t s : uniq) {
            append(s, class_of(key_of[s]));
        }
        uniq.clear();
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

// the weight whose data t reads: t itself, or the weight it views whole (a later visit of a looped layer can hold such a view)
static const ggml_tensor * llama_moe_cache_weight_of(const ggml_tensor * t) {
    while (t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
            ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
        t = t->view_src;
    }
    return t;
}

// LLAMA_MOE_CACHE_DEDUPE=0: the layers that read the same expert weights (looped layers) get one cache entry each
static bool llama_moe_cache_dedupe() {
    const char * env = getenv("LLAMA_MOE_CACHE_DEDUPE");
    return env == nullptr || strcmp(env, "0") != 0;
}

// the layers a context of ctx_type executes: a target context never runs the embedded NextN/MTP layers after the trunk
// and an MTP context runs only them (same rule as the KV cache layer filter in llama-model.cpp)
// models that repurpose n_layer_nextn for a router layer the trunk attends, or that have no trunk, keep every layer
// LLAMA_MOE_CACHE_SKIP_MTP=0 caches every layer again
static void llama_moe_cache_layer_range(const llama_model & model, enum llama_context_type ctx_type, size_t & il_begin, size_t & il_end) {
    const auto & hp = model.hparams;
    const char * env = getenv("LLAMA_MOE_CACHE_SKIP_MTP");
    const bool skip = env == nullptr || strcmp(env, "0") != 0;
    const bool has_mtp_layers = skip && hp.n_layer_nextn > 0 && hp.n_layer() > 0 && hp.router_layer < 0 && hp.n_layer() < model.layers.size();
    il_begin = 0;
    il_end   = model.layers.size();
    if (has_mtp_layers) {
        if (ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            il_begin = hp.n_layer();
        } else {
            il_end   = hp.n_layer();
        }
    }
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static std::vector<ggml_tensor *> llama_moe_cache_layer_biases(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_exps_b, layer.ffn_up_exps_b, layer.ffn_down_exps_b, layer.ffn_gate_up_exps_b }) {
        if (t != nullptr && llama_moe_cache_is_host_weight(t)) {
            res.push_back(t);
        }
    }
    return res;
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__) && TARGET_OS_IOS
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__) && TARGET_OS_IOS
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__) && TARGET_OS_IOS
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), or -lm mmap with LLAMA_MOE_CACHE_PIN_MMAP=1, page-lock the mmap'd data of these weights in place for faster uploads
    // default cap is half of RAM minus 4 GiB (divided among GPUs on Windows); override with LLAMA_MOE_CACHE_PIN_MAX_MIB or LLAMA_MOE_CACHE_PIN_FRAC
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        const char * env_pin_mmap = getenv("LLAMA_MOE_CACHE_PIN_MMAP");
        const bool pin_mmap = env_pin_mmap != nullptr && atoi(env_pin_mmap) != 0;
        const bool mode_ok = model.load_mode() == LLAMA_LOAD_MODE_AUTO || (pin_mmap && model.load_mode() == LLAMA_LOAD_MODE_MMAP);
        if (!mode_ok || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free (overridable via LLAMA_MOE_CACHE_PIN_MAX_MIB / LLAMA_MOE_CACHE_PIN_FRAC)
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        double pin_frac = 0.5;
        if (const char * env_frac = getenv("LLAMA_MOE_CACHE_PIN_FRAC"); env_frac != nullptr && *env_frac != '\0') {
            const double v = atof(env_frac);
            if (v > 0.0 && v <= 0.95) {
                pin_frac = v;
            }
        }
        const size_t cap_by_frac = (size_t) ((double) ram_total * pin_frac);
        size_t budget = cap_by_frac > margin ? cap_by_frac - margin : 0;
        if (const char * env_mib = getenv("LLAMA_MOE_CACHE_PIN_MAX_MIB"); env_mib != nullptr && *env_mib != '\0') {
            const long long v = atoll(env_mib);
            if (v > 0) {
                budget = (size_t) v * 1024ull * 1024ull;
            }
        }
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // Host-routed Gemma: only the down projection can arrive after the gate/up matmul.
    // The cache owns one copy queue. Source pointers refer to immutable expert weights.
    struct down_dma {
        bool enabled = false;
        bool general = false;
        bool tried   = false;
        ggml_backend_ptr queue;
        ggml_backend_event_ptr start, ready;
        struct region { const void * src; size_t offset, size; ggml_tensor * bank = nullptr; };
        static constexpr int max_parts = 128;
        region parts[max_parts];
        size_t splits = 0;
        size_t immediate = 0;
        int count = 0;
        int join  = 0;
        bool wait_start = true;
        ggml_tensor * bank = nullptr;

        ~down_dma() {
            if (tried) {
                LLAMA_LOG_INFO("MoE down DMA: %zu split waits, %zu serial fallbacks\n", splits, immediate);
            }
        }

        void init(const llama_model & model, ggml_backend_t backend) {
            static const bool opt_gemma = [] {
                const char * value = std::getenv("LLAMA_MOE_CACHE_GEMMA_DMA");
                return value && std::strcmp(value, "1") == 0;
            }();
            static const bool opt_general = [] {
                const char * value = std::getenv("LLAMA_MOE_CACHE_DOWN_DMA");
                return value && std::strcmp(value, "1") == 0;
            }();
            const bool want_gemma = opt_gemma && model.arch == LLM_ARCH_GEMMA4 && model.hparams.n_expert_used_max() == 8;
            if (want_gemma || opt_general) {
                const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
                enabled = reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && ggml_backend_reg_dev_count(reg) == 1;
                general = enabled && opt_general;
            }
        }

        // Ignore metadata views, but reject any earlier reader of the down bank.
        static int boundary(ggml_cgraph * graph, ggml_tensor * gate, ggml_tensor * down) {
            bool seen_gate = false;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * t = ggml_graph_node(graph, i);
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                    continue;
                }
                if (t->op != GGML_OP_GET_ROWS && t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_GLU &&
                        t->op != GGML_OP_UNARY && t->op != GGML_OP_MUL && t->op != GGML_OP_SCALE && t->op != GGML_OP_CONT) {
                    return 0;
                }
                for (int k = 0; k < GGML_MAX_SRC; ++k) {
                    const ggml_tensor * src = t->src[k];
                    if (!src) {
                        continue;
                    }
                    const ggml_tensor * base = src->view_src ? src->view_src : src;
                    if (base == down) {
                        return seen_gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID ? i : 0;
                    }
                    seen_gate |= base == gate && k == 0 && t->op == GGML_OP_MUL_MAT_ID;
                }
            }
            return 0;
        }

        static int boundary_two_pass(ggml_cgraph * graph, ggml_tensor * first_bank) {
            int seen = 0;
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                const ggml_tensor * t = ggml_graph_node(graph, i);
                if (t->op == GGML_OP_MUL_MAT_ID && t->src[0] != nullptr) {
                    const ggml_tensor * base = t->src[0]->view_src ? t->src[0]->view_src : t->src[0];
                    if (base == first_bank && ++seen == 2) {
                        return i;
                    }
                }
            }
            return 0;
        }

        void ensure_queue(ggml_backend_t backend) {
            if (!tried) {
                tried = true;
                const auto dev = ggml_backend_get_device(backend);
                queue.reset(ggml_backend_dev_init(dev, nullptr));
                start.reset(ggml_backend_event_new(dev));
                ready.reset(ggml_backend_event_new(dev));
                if (!start || !ready) {
                    queue.reset();
                }
            }
        }

        using h2d_batch_fn_t = bool (*)(ggml_backend_t, void * const *, const void * const *, const size_t *, size_t);

        void submit(ggml_backend_t backend, ggml_cgraph * graph, ggml_backend_sched_t sched, h2d_batch_fn_t batch_fn = nullptr) {
            ensure_queue(backend);
            // The gate, scales and slot map are now enqueued. Give them PCIe priority when wait_start is set.
            if (queue && wait_start) {
                ggml_backend_event_record(start.get(), backend);
                ggml_backend_event_wait(queue.get(), start.get());
            }
            ggml_backend_t target = queue ? queue.get() : backend;
            bool batched = false;
            if (batch_fn != nullptr && count >= 2) {
                void * dsts[max_parts];
                const void * srcs[max_parts];
                size_t sizes[max_parts];
                bool ok = true;
                for (int i = 0; i < count; ++i) {
                    ggml_tensor * b = parts[i].bank ? parts[i].bank : bank;
                    if (b == nullptr || b->data == nullptr) {
                        ok = false;
                        break;
                    }
                    dsts[i]  = (char *) b->data + parts[i].offset;
                    srcs[i]  = parts[i].src;
                    sizes[i] = parts[i].size;
                }
                if (ok) {
                    batched = batch_fn(target, dsts, srcs, sizes, (size_t) count);
                }
            }
            if (!batched) {
                for (int i = 0; i < count; ++i) {
                    const auto & p = parts[i];
                    ggml_tensor * b = p.bank ? p.bank : bank;
                    ggml_backend_tensor_set_async(target, b, p.src, p.offset, p.size);
                }
            }
            count = 0;
            wait_start = true;
            if (queue) {
                ggml_backend_event_record(ready.get(), queue.get());
                if (ggml_backend_sched_set_copy_wait(sched, graph, join, ready.get())) {
                    if (++splits == 1) {
                        LLAMA_LOG_INFO("%s: first MoE async DMA split at node %d\n", __func__, join);
                    }
                    return;
                }
                ggml_backend_event_wait(backend, ready.get());
            }
            ++immediate;
        }
    } dma;

    struct next_layer_prefetch {
        struct part { ggml_tensor * bank; const void * src; size_t offset, size; };
        static constexpr int max_parts = 192;
        part parts[max_parts];
        int count = 0;
        bool inflight = false;
        ggml_backend_event_ptr ready;
        size_t total_experts = 0;
        size_t total_bytes   = 0;
        size_t total_calls   = 0;

        ~next_layer_prefetch() {
            if (total_calls > 0) {
                LLAMA_LOG_INFO("MoE next-layer prefetch: %zu calls, %zu experts (%.2f MiB)\n",
                    total_calls, total_experts, total_bytes / (1024.0 * 1024.0));
            }
        }

        void wait_on(ggml_backend_t backend) {
            if (inflight && ready) {
                ggml_backend_event_wait(backend, ready.get());
                inflight = false;
            }
        }

        void sync_host(down_dma & d) {
            if (inflight && d.queue) {
                ggml_backend_synchronize(d.queue.get());
                inflight = false;
            }
            count = 0;
        }

        void ensure_ready(ggml_backend_t backend) {
            if (!ready) {
                ready.reset(ggml_backend_event_new(ggml_backend_get_device(backend)));
            }
        }

        void submit_on_queue(down_dma & d, bool dma_already_synced, down_dma::h2d_batch_fn_t batch_fn = nullptr) {
            if (count == 0 || !d.queue || !ready) {
                count = 0;
                return;
            }
            if (!dma_already_synced && d.start) {
                ggml_backend_event_wait(d.queue.get(), d.start.get());
            }
            bool batched = false;
            if (batch_fn != nullptr && count >= 2) {
                void * dsts[max_parts];
                const void * srcs[max_parts];
                size_t sizes[max_parts];
                bool ok = true;
                for (int i = 0; i < count; ++i) {
                    if (parts[i].bank == nullptr || parts[i].bank->data == nullptr) {
                        ok = false;
                        break;
                    }
                    dsts[i]  = (char *) parts[i].bank->data + parts[i].offset;
                    srcs[i]  = parts[i].src;
                    sizes[i] = parts[i].size;
                }
                if (ok) {
                    batched = batch_fn(d.queue.get(), dsts, srcs, sizes, (size_t) count);
                }
            }
            if (!batched) {
                for (int i = 0; i < count; ++i) {
                    const auto & p = parts[i];
                    ggml_backend_tensor_set_async(d.queue.get(), p.bank, p.src, p.offset, p.size);
                }
            }
            ggml_backend_event_record(ready.get(), d.queue.get());
            // Flush Windows WDDM command queue on d.queue immediately so prefetch DMA starts during layer il+1 Attention!
            typedef void (*flush_fn_t)(ggml_backend_t);
            static flush_fn_t cached_flush = nullptr;
            static bool flush_init = false;
            if (!flush_init) {
                ggml_backend_dev_t dev = ggml_backend_get_device(d.queue.get());
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                cached_flush = reg ? (flush_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_flush") : nullptr;
                flush_init = true;
            }
            if (cached_flush) {
                cached_flush(d.queue.get());
            }
            inflight = true;
            count = 0;
            total_calls++;
        }

        void submit(ggml_backend_t backend, down_dma & d, bool dma_already_synced, down_dma::h2d_batch_fn_t batch_fn = nullptr) {
            if (count == 0) {
                return;
            }
            d.ensure_queue(backend);
            ensure_ready(backend);
            if (!dma_already_synced && d.start) {
                ggml_backend_event_record(d.start.get(), backend);
            }
            submit_on_queue(d, dma_already_synced, batch_fn);
        }
    } next_pf;

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches, the experts shared by several layers counted once
        bool   shared     = false; // some of its layers read the experts of another layer
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    struct seed_rec {
        const ggml_tensor * w;
        const ggml_tensor * bank;
        int32_t expert;
        int32_t slot;
    };

    // the layer being seeded from a large batch, per group: with several devices the copies of their splits can interleave
    struct seed_state {
        int32_t il = -1;
        std::vector<int32_t> old_slots;
        std::vector<moe_cache_lru::fill> fills;
        uint32_t done = 0;
        std::vector<seed_rec> pending;

        std::vector<int32_t> old_key_of;
        std::vector<int32_t> old_prev;
        std::vector<int32_t> old_next;
        std::vector<int8_t>  old_list_of;
        std::array<int32_t, moe_cache_lru::n_class> old_head = {};
        std::array<int32_t, moe_cache_lru::n_class> old_tail = {};
        struct use_rec {
            int32_t key;
            float   crf;
            int64_t last_use;
        };
        std::vector<use_rec> old_use;
        uint64_t gen = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_owners = 0;             // layers with their own experts, the others read the experts of an earlier layer
        int32_t n_slots = 0;
        moe_cache_lru lru;
        uint64_t gen = 0;
        seed_state sd;

        ggml_tensor * map   = nullptr;
        ggml_tensor * state = nullptr;
        uint64_t dev_gen    = UINT64_MAX;
        bool     dev_newer  = false;
        int64_t  dev_tokens = 0;
        size_t   expert_bytes = 0;
        bool     dev_ok       = false;
        bool     dev_lookup   = false;

        // the state of the cache on the device, for the lookups within the graph (see build_lookup and ggml_internal_cache_assign)
        // a graph looks up all the layers of the group on one side: the host (lru and the slot maps) or the device
        // the state is copied to the other side before a graph that looks up there (see input)
        struct {
            ggml_context_ptr ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * map      = nullptr; // I32 [n_expert, n_layer]
            ggml_tensor * lru      = nullptr; // I32 the lists, the slots in use, the log
            ggml_tensor * crf      = nullptr; // F32 [n_expert, n_layer]
            ggml_tensor * last_use = nullptr; // I64 [n_expert, n_layer]
            ggml_tensor * clock    = nullptr; // I64 [n_layer + 2] then the hits and the misses
            ggml_tensor * decay    = nullptr; // F32 moe_cache_lru::device_tables
            bool    ok         = false; // the device looks up and fills the cache within the graph
            bool    host_newer = true;  // the host changed the cache since the last upload
            bool    dev_newer  = false; // the graphs since the last download may have changed the cache on the device
            int64_t counts[2]  = {};    // hits and misses of the device at the last download
        } dev;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t owner = -1;                 // the layer whose cache entry it reads: itself, or the first layer with the same experts
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * slot_map_2p = nullptr;     // I32 [2, n_expert] for two-pass host DMA (col 0 = hits, col 1 = misses)
        ggml_tensor * slot_map_2p_cpu = nullptr; // two-pass variant with CPU part
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        ggml_tensor * prefetch_ids = nullptr; // optional I32 predicted expert IDs for layer il+1
        ggml_tensor * prefetch_act = nullptr; // optional F32 [n_embd, n_tok] post-ffn_norm activation for CPU predictor
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<const void *> host_dev;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t calls  = 0;
    };

    static constexpr int64_t max_batch = 32;
    static_assert(max_batch == llama_moe_cache::n_small_max, "the small ubatches of the cache");

    static constexpr size_t min_copy_bytes = 4u*1024*1024;

    // tokens per ubatch that look up and fill the cache within the graph (see build_lookup)
    static constexpr int64_t max_in_graph = 8;

    int32_t n_expert_used;
    bool    no_alloc;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;
    stats stats_upload;
    stats stats_seed;
    size_t n_batches        = 0;
    size_t n_large_ubatches = 0;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    struct slot_map_info {
        int32_t il;
        bool    has_cpu;
        bool    two_pass;
    };
    std::unordered_map<const ggml_tensor *, slot_map_info> layer_of; // slot map -> layer metadata
    bool two_pass_host = false;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> resident;

    std::vector<int32_t> ids;
    ggml_tensor * ids_pin = nullptr;
    down_dma::h2d_batch_fn_t h2d_batch_fn = nullptr;

    // CPU-side cross-layer router predictor (Strata RouterLookahead style, INT8 L3-resident + background thread)
    struct cpu_predictor {
        bool enabled = false;
        int  mode    = 1; // 1=GPU VRAM reserved slots, 2=CPU L3 prefetch only, 3=both
        int  n_pf_slots = 1;
        int  max_pf  = 1;
        int  max_rank = 1; // 0=top-1 (89% prec), 1=top-2 (86-87% prec, r==0 sorted first)
        int  tight_rank = -1; // optional rank cap when per-layer budget == 1 (-1 = use max_rank)
        int  min_votes = 1;
        int  budget_mode = 2; // 0=unconditional, 1=fills_cap-n_fills, 2=slack(fills,cpu), 3=min(fills_cap,slack)
        int  fills_cap = 3;
        float slack_ms = 0.65f;
        int  l2_mode = 0; // 0=off, 1=hybrid L-2 (r==0) on fills==0 with spare budget, 2=any layer with spare budget
        bool bias_on_logits = false;
        int32_t n_embd   = 0;
        int32_t n_expert = 0;
        // Per layer il (0..n_layer-2): pre-scaled INT8 router weights [n_expert, n_embd] + row scales + row sums + F32 bias
        // 39 * 384 * 5120 * 1 B = 73.1 MiB -> fits 100% inside Ryzen 9 9950X3D 96 MiB 3D V-Cache L3!
        std::vector<std::vector<int8_t>> w_i8;
        std::vector<std::vector<float>>  w_sc;
        std::vector<std::vector<float>>  w_sum;
        std::vector<std::vector<float>>  bias;
        std::vector<std::vector<float>>  norm_ratio; // [il][n_embd] = ffn_norm[il+1] / ffn_norm[il] for zero-RAM L-2 reuse
        std::vector<float> act_copy; // private copy of [n_tok, n_embd] for background worker

        // Background worker state (100% race-free: kicked after dma.submit(), waited before next layer's copy)
        struct job {
            int32_t il = -1;
            int32_t n_tok = 0;
            int32_t budget = 0;
            int32_t n_fills = 0;
            ggml_backend_t backend = nullptr;
            bool had_dma = false;
        };
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread worker;
        bool stop = false;
        bool busy = false;
        bool has_job = false;
        job  cur_job;
        std::function<void(const job &)> run_fn;

        // Pending job prepared in pimpl->copy() and kicked after dma.submit()
        bool pending_kick = false;
        job  next_job;

        // Stats
        std::atomic<int64_t> tot_preds{0}, tot_hits{0}, tot_calls{0};
        std::atomic<int64_t> tot_skips{0}, tot_b1{0}, tot_b2{0}, tot_l2_preds{0}, tot_layers{0};
        double tot_pred_us = 0.0;
        double tot_wait_us = 0.0;

        int32_t compute_budget(int32_t n_fills, int32_t n_cpu) const {
            if (budget_mode == 0) {
                return max_pf;
            }
            int32_t b_cap = max_pf;
            if (budget_mode == 1 || budget_mode == 3) {
                b_cap = std::clamp(fills_cap - n_fills, 0, max_pf);
            }
            int32_t b_slack = max_pf;
            if (budget_mode == 2 || budget_mode == 3) {
                // Conservative per-layer slack model:
                // Only budget n_pf experts when fills + next_pf fits inside cpu_run + next-layer Attn slack
                // without spilling past the ~0.35 ms Attention window into copy_wt / sel D2H sync_wait.
                const float t_fills = (float) n_fills * (n_cpu > 0 ? 0.39f : 0.25f);
                const float t_cpu   = 0.10f + (float) n_cpu * 0.43f;
                const float t_pred  = (n_cpu == 0) ? 0.24f : 0.40f;
                const float t_start = std::max(t_fills, t_pred);
                const float rem_ms  = (t_cpu + slack_ms) - t_start;
                const float pf_unit = (n_cpu == 0) ? 0.26f : 0.38f;
                b_slack = rem_ms > 0.0f ? std::clamp((int32_t) std::floor(rem_ms / pf_unit), 0, max_pf) : 0;
            }
            return std::min(b_cap, b_slack);
        }

        void init(const llama_model & model, std::function<void(const job &)> fn) {
            const char * e = std::getenv("LLAMA_MOE_CPU_PF");
            enabled = e != nullptr && std::atoi(e) != 0;
            if (!enabled) return;
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_MODE"))       mode        = std::atoi(v);
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_SLOTS"))      n_pf_slots  = std::max(0, std::atoi(v));
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_MAX"))        max_pf      = std::max(0, std::atoi(v));
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_RANK"))       max_rank    = std::clamp(std::atoi(v), 0, 5);
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_TIGHT_RANK")) tight_rank  = std::clamp(std::atoi(v), -1, 5);
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_VOTES"))      min_votes   = std::max(1, std::atoi(v));
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_BUDGET"))     budget_mode = std::atoi(v);
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_FILLS_CAP"))  fills_cap   = std::max(0, std::atoi(v));
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_SLACK_MS"))   slack_ms    = std::max(0.0f, (float) std::atof(v));
            if (const char * v = std::getenv("LLAMA_MOE_CPU_PF_L2"))         l2_mode     = std::atoi(v);
            if (std::getenv("LLAMA_MOE_CPU_PF_SLOTS") == nullptr) {
                n_pf_slots = std::max(n_pf_slots, max_pf + (l2_mode > 0 ? 1 : 0));
            }
            bias_on_logits = model.hparams.router_bias_on_logits;
            const size_t nl = model.layers.size();
            w_i8.resize(nl);
            w_sc.resize(nl);
            w_sum.resize(nl);
            bias.resize(nl);
            if (l2_mode > 0) {
                norm_ratio.resize(nl);
            }
            size_t total_b = 0;
            std::vector<float> fn_cur, fn_nxt, wg;
            for (size_t il = 0; il + 1 < nl; ++il) {
                const auto & lc = model.layers[il];
                const auto & ln = model.layers[il + 1];
                if (!lc.ffn_norm || !ln.ffn_norm || !ln.ffn_gate_inp) continue;
                if (lc.ffn_norm->type != GGML_TYPE_F32 || ln.ffn_norm->type != GGML_TYPE_F32 || ln.ffn_gate_inp->type != GGML_TYPE_F32) continue;
                n_embd   = (int32_t) ln.ffn_gate_inp->ne[0];
                n_expert = (int32_t) ln.ffn_gate_inp->ne[1];
                fn_cur.resize(n_embd);
                fn_nxt.resize(n_embd);
                wg.resize((size_t) n_embd * n_expert);
                ggml_backend_tensor_get(lc.ffn_norm,     fn_cur.data(), 0, (size_t) n_embd * sizeof(float));
                ggml_backend_tensor_get(ln.ffn_norm,     fn_nxt.data(), 0, (size_t) n_embd * sizeof(float));
                ggml_backend_tensor_get(ln.ffn_gate_inp, wg.data(),     0, wg.size() * sizeof(float));
                std::vector<float> ratio(n_embd);
                for (int32_t j = 0; j < n_embd; ++j) {
                    ratio[j] = (std::fabs(fn_cur[j]) > 1e-12f) ? (fn_nxt[j] / fn_cur[j]) : 0.0f;
                }
                if (l2_mode > 0) {
                    norm_ratio[il] = ratio;
                }
                w_i8[il].resize(wg.size());
                w_sc[il].resize(n_expert);
                w_sum[il].resize(n_expert);
                for (int32_t ex = 0; ex < n_expert; ++ex) {
                    const float * src = wg.data() + (size_t) ex * n_embd;
                    int8_t      * dst = w_i8[il].data() + (size_t) ex * n_embd;
                    float amax = 0.0f;
                    for (int32_t j = 0; j < n_embd; ++j) {
                        const float v = std::fabs(src[j] * ratio[j]);
                        if (v > amax) amax = v;
                    }
                    const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                    const float inv = sc > 0.0f ? (127.0f / amax) : 0.0f;
                    w_sc[il][ex] = sc;
                    int64_t rsum = 0;
                    for (int32_t j = 0; j < n_embd; ++j) {
                        const int q = std::clamp((int) std::lround(src[j] * ratio[j] * inv), -127, 127);
                        dst[j] = (int8_t) q;
                        rsum += q;
                    }
                    w_sum[il][ex] = (float) rsum;
                }
                total_b += w_i8[il].size();
                if (ln.ffn_exp_probs_b && ln.ffn_exp_probs_b->type == GGML_TYPE_F32) {
                    bias[il].resize(n_expert);
                    ggml_backend_tensor_get(ln.ffn_exp_probs_b, bias[il].data(), 0, (size_t) n_expert * sizeof(float));
                }
            }
            if (n_embd > 0) {
                act_copy.resize((size_t) n_embd * 16);
                run_fn = std::move(fn);
                worker = std::thread([this]() {
                    for (;;) {
                        job j;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() { return stop || has_job; });
                            if (stop) break;
                            j = cur_job;
                            has_job = false;
                            busy = true;
                        }
                        run_fn(j);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            busy = false;
                        }
                        cv_done.notify_one();
                    }
                });
                LLAMA_LOG_INFO("MoE CPU predictor: enabled (mode=%d, slots=%d, max_pf=%d, max_rank=%d, tight_rank=%d, min_votes=%d, budget=%d, fills_cap=%d, slack_ms=%.2f, l2=%d, %.1f MiB INT8 L3-fit routers, bg thread)\n",
                    mode, n_pf_slots, max_pf, max_rank, tight_rank, min_votes, budget_mode, fills_cap, slack_ms, l2_mode, total_b / (1024.0 * 1024.0));
            } else {
                enabled = false;
            }
        }

        void wait_done() {
            if (!enabled) return;
            std::unique_lock<std::mutex> lk(mu);
            if (!has_job && !busy) return;
            const int64_t tw0 = ggml_time_us();
            cv_done.wait(lk, [&]() { return !has_job && !busy; });
            tot_wait_us += (double) (ggml_time_us() - tw0);
        }

        void kick(const job & j) {
            if (!enabled) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                cur_job = j;
                has_job = true;
            }
            cv_work.notify_one();
        }

        ~cpu_predictor() {
            if (worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    stop = true;
                }
                cv_work.notify_one();
                worker.join();
            }
            if (tot_calls.load() > 0 || tot_skips.load() > 0) {
                const int64_t c = tot_calls.load();
                const int64_t p = tot_preds.load();
                const int64_t h = tot_hits.load();
                LLAMA_LOG_INFO("[PROF_DEC cpu_pf] calls=%lld skips=%lld (b1=%lld b2=%lld l2=%lld) preds=%lld hits=%lld (prec=%.1f%%) | avg_pred=%.1f us/L (%.2f ms/39L) | bg_wait=%.2f ms/39L\n",
                    (long long) c, (long long) tot_skips.load(), (long long) tot_b1.load(), (long long) tot_b2.load(), (long long) tot_l2_preds.load(),
                    (long long) p, (long long) h, p ? 100.0 * h / p : 0.0,
                    c ? tot_pred_us / c : 0.0, c ? 39.0 * (tot_pred_us / c) / 1000.0 : 0.0, c ? 39.0 * (tot_wait_us / c) / 1000.0 : 0.0);
            }
        }

#if defined(__AVX512VNNI__) || defined(_MSC_VER)
        template <int NTOK>
        static void vnni_dots_2x(const int8_t * wrow0, const int8_t * wrow1, const uint8_t * act_u8, int32_t nd,
                                 float s0, float sum0, float s1, float sum1,
                                 const float * x_sc, const float * x_min, float * dots0, float * dots1) {
            __m512i acc0[NTOK], acc1[NTOK];
            for (int t = 0; t < NTOK; ++t) {
                acc0[t] = _mm512_setzero_si512();
                acc1[t] = _mm512_setzero_si512();
            }
            for (int32_t j = 0; j + 64 <= nd; j += 64) {
                const __m512i vw0 = _mm512_loadu_si512((const __m512i *) (wrow0 + j));
                const __m512i vw1 = _mm512_loadu_si512((const __m512i *) (wrow1 + j));
                for (int t = 0; t < NTOK; ++t) {
                    const __m512i vx = _mm512_loadu_si512((const __m512i *) (act_u8 + (size_t) t * nd + j));
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], vx, vw0);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], vx, vw1);
                }
            }
            for (int t = 0; t < NTOK; ++t) {
                dots0[t] = s0 * (x_sc[t] * (float) _mm512_reduce_add_epi32(acc0[t]) + x_min[t] * sum0);
                dots1[t] = s1 * (x_sc[t] * (float) _mm512_reduce_add_epi32(acc1[t]) + x_min[t] * sum1);
            }
        }
#endif

        // Fast AVX-512 VNNI INT8xUINT8 GEMM: W_pred[il] [n_expert, n_embd] INT8 x act [n_tok, n_embd] UINT8 -> top misses
        void predict(int32_t il, const float * act, int32_t n_tok, const int32_t * next_slots, int32_t cap_slots,
                     const float * next_crf, std::vector<int32_t> & out_exps, int32_t rank_ovr = -1, int32_t limit_ovr = -1) {
            out_exps.clear();
            const int32_t lim = limit_ovr >= 0 ? limit_ovr : max_pf;
            if (!enabled || lim <= 0 || il < 0 || (size_t) il >= w_i8.size() || w_i8[il].empty() || n_tok <= 0 || n_tok > 8) {
                return;
            }
            const int64_t t0 = ggml_time_us();
            const int8_t * W  = w_i8[il].data();
            const float  * S  = w_sc[il].data();
            const float  * RS = w_sum[il].data();
            const float  * B  = bias[il].empty() ? nullptr : bias[il].data();
            const int32_t ne = n_expert;
            const int32_t nd = n_embd;
            const int32_t k_top = (rank_ovr >= 0 ? std::clamp(rank_ovr, 0, 5) : max_rank) + 1;

            // Quantize act [n_tok, nd] to uint8_t (0..255) once (~2 us) for 64-MAC/clk AVX-512 VNNI dpbusd
            static thread_local std::vector<uint8_t> act_u8;
            if ((int32_t) act_u8.size() < 8 * nd) act_u8.resize((size_t) 8 * nd);
            float x_min[8], x_sc[8];
            for (int32_t t = 0; t < n_tok; ++t) {
                const float * xr = act + (size_t) t * nd;
                float mn = xr[0], mx = xr[0];
                for (int32_t j = 1; j < nd; ++j) {
                    if (xr[j] < mn) mn = xr[j];
                    if (xr[j] > mx) mx = xr[j];
                }
                x_min[t] = mn;
                const float span = mx - mn;
                x_sc[t] = span > 1e-12f ? (span / 255.0f) : 0.0f;
                const float inv = span > 1e-12f ? (255.0f / span) : 0.0f;
                uint8_t * qr = act_u8.data() + (size_t) t * nd;
                for (int32_t j = 0; j < nd; ++j) {
                    const int q = (int) ((xr[j] - mn) * inv + 0.5f);
                    qr[j] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
                }
            }

            float   top_sc[8][6];
            int32_t top_id[8][6];
            for (int32_t t = 0; t < n_tok; ++t) {
                for (int32_t r = 0; r < k_top; ++r) {
                    top_sc[t][r] = -1e30f;
                    top_id[t][r] = -1;
                }
            }

            auto update_top = [&](int32_t e, const float * dots) {
                const float bv = B ? B[e] : 0.0f;
                for (int32_t t = 0; t < n_tok; ++t) {
                    float sc;
                    if (bias_on_logits) {
                        sc = dots[t] + bv;
                    } else {
                        const float x = dots[t];
                        const float sp = x > 20.0f ? x : (x < -12.0f ? 0.0f : std::log1p(std::exp(x)));
                        sc = std::sqrt(sp) + bv;
                    }
                    if (sc > top_sc[t][k_top - 1]) {
                        int32_t r = k_top - 1;
                        while (r > 0 && sc > top_sc[t][r - 1]) {
                            top_sc[t][r] = top_sc[t][r - 1];
                            top_id[t][r] = top_id[t][r - 1];
                            --r;
                        }
                        top_sc[t][r] = sc;
                        top_id[t][r] = e;
                    }
                }
            };

            int32_t e = 0;
#if defined(__AVX512VNNI__) || defined(_MSC_VER)
            if (n_tok >= 1 && n_tok <= 6) {
                for (; e + 1 < ne; e += 2) {
                    const int8_t * w0 = W + (size_t) e * nd;
                    const int8_t * w1 = w0 + nd;
                    float d0[8], d1[8];
                    switch (n_tok) {
                        case 1: vnni_dots_2x<1>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                        case 2: vnni_dots_2x<2>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                        case 3: vnni_dots_2x<3>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                        case 4: vnni_dots_2x<4>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                        case 5: vnni_dots_2x<5>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                        case 6: vnni_dots_2x<6>(w0, w1, act_u8.data(), nd, S[e], RS[e], S[e+1], RS[e+1], x_sc, x_min, d0, d1); break;
                    }
                    update_top(e, d0);
                    update_top(e + 1, d1);
                }
            }
#endif
            for (; e < ne; ++e) {
                const int8_t * wrow = W + (size_t) e * nd;
                const float row_s = S[e];
                const float row_sum = RS[e];
                float dots[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#if defined(__AVX512VNNI__) || defined(_MSC_VER)
                __m512i acc[8];
                for (int32_t t = 0; t < n_tok; ++t) acc[t] = _mm512_setzero_si512();
                for (int32_t j = 0; j + 64 <= nd; j += 64) {
                    const __m512i vw = _mm512_loadu_si512((const __m512i *) (wrow + j));
                    for (int32_t t = 0; t < n_tok; ++t) {
                        const __m512i vx = _mm512_loadu_si512((const __m512i *) (act_u8.data() + (size_t) t * nd + j));
                        acc[t] = _mm512_dpbusd_epi32(acc[t], vx, vw);
                    }
                }
                for (int32_t t = 0; t < n_tok; ++t) {
                    const int32_t idot = _mm512_reduce_add_epi32(acc[t]);
                    dots[t] = row_s * (x_sc[t] * (float) idot + x_min[t] * row_sum);
                }
#else
                for (int32_t j = 0; j < nd; ++j) {
                    const float wv = (float) wrow[j] * row_s;
                    for (int32_t t = 0; t < n_tok; ++t) dots[t] += wv * act[(size_t) t * nd + j];
                }
#endif
                update_top(e, dots);
            }

            static thread_local std::vector<int32_t> votes, brank, cands;
            if ((int32_t) votes.size() < ne) { votes.assign(ne, 0); brank.assign(ne, 999); }
            cands.clear();
            for (int32_t t = 0; t < n_tok; ++t) {
                for (int32_t r = 0; r < k_top; ++r) {
                    const int32_t e = top_id[t][r];
                    if (e < 0 || next_slots[e] < cap_slots) continue;
                    if (votes[e] == 0) {
                        cands.push_back(e);
                        brank[e] = r;
                    } else if (r < brank[e]) {
                        brank[e] = r;
                    }
                    votes[e]++;
                }
            }
            std::sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                if (brank[a] != brank[b]) return brank[a] < brank[b];
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                return next_crf[a] > next_crf[b];
            });
            for (int32_t e : cands) {
                if (votes[e] >= min_votes && (int) out_exps.size() < lim) {
                    out_exps.push_back(e);
                }
            }
            for (int32_t e : cands) { votes[e] = 0; brank[e] = 999; }

            const double dt_us = (double) (ggml_time_us() - t0);
            tot_pred_us += dt_us;
            ++tot_calls;
        }

        void log_progress_if_due() {
            const int64_t l = ++tot_layers;
            if (l % 975 == 0) {
                const int64_t c = tot_calls.load();
                const int64_t p = tot_preds.load();
                const int64_t h = tot_hits.load();
                LLAMA_LOG_INFO("[PROF_DEC cpu_pf] layers=%lld calls=%lld skips=%lld (b1=%lld b2=%lld l2=%lld) preds=%lld hits=%lld (prec=%.1f%%) | avg_pred=%.1f us/L (%.2f ms/39L) | bg_wait=%.2f ms/39L\n",
                    (long long) l, (long long) c, (long long) tot_skips.load(), (long long) tot_b1.load(), (long long) tot_b2.load(), (long long) tot_l2_preds.load(),
                    (long long) p, (long long) h, p ? 100.0 * h / p : 0.0,
                    c ? tot_pred_us / c : 0.0, c ? 39.0 * (tot_pred_us / c) / 1000.0 : 0.0, c ? 39.0 * (tot_wait_us / c) / 1000.0 : 0.0);
            }
        }
    } cpu_pf;

    ggml_tensor * act_pin = nullptr;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    bool seed_enabled = true;
    std::vector<int32_t> seed_ids;
    std::vector<std::vector<int32_t>> seed_counts;
    std::vector<ggml_backend_copy_region> seed_regions;
    size_t seed_unstaged = 0;

    bool seed_check = false;
    std::vector<seed_rec> seed_committed;
    size_t seed_checked    = 0;
    size_t seed_mismatches = 0;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor
    bool vram_lent = false;

    // Prefill routing tally & reclaim pre-warming (under LLAMA_MOE_CACHE_PREFILL_BORROW=1)
    bool     prefill_prep_enabled = true;
    float    prefill_fill_frac    = 0.10f;
    float    prefill_decay_hl     = 0.0f;
    float    prefill_crf_scale    = 16.0f;
    bool     prefill_global_rank  = true;
    float    cold_cpu_share_f     = 0.25f;
    uint32_t cold_cpu_share_q     = 0;

    struct prefill_tally {
        std::vector<std::vector<float>> score;
        std::vector<double> tok_weight;
        int64_t n_tokens   = 0;
        int64_t n_ubatches = 0;

        void reset(size_t n_layers) {
            score.assign(n_layers, {});
            tok_weight.assign(n_layers, 0.0);
            n_tokens   = 0;
            n_ubatches = 0;
        }
    } pf_tally;

    bool device_lookup = false;
    bool device_lookup_forced = false; // LLAMA_MOE_CACHE_DEVICE=1: also for pools below LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS tokens

    // CPU expert pool (LLAMA_MOE_CPU_POOL=1 with a CPU share): the device lookup of small batches leaves cpu_share of the misses to
    // persistent CPU workers (ggml-cpu-experts.h), which compute them while the device computes the other experts
    bool pool_mode = false;
    int64_t pool_n_prepare = 0;
    bool pool_warned_layer = false;
    bool pool_overlap = true; // LLAMA_MOE_CPU_POOL_OVERLAP=0: the lookup copies its misses before the job for the CPU is sent
    const ggml_cpu_expert_pool_i * pool_api = nullptr;
    ggml_cpu_expert_pool * pool = nullptr;
    int32_t pool_channel   = -1;
    ggml_backend_buffer_t pool_mb_buf = nullptr;
    char *  pool_mb        = nullptr; // host address of the mailbox
    char *  pool_mb_dev    = nullptr; // its device address
    void (*pool_unmap)(void *) = nullptr;
    int64_t pool_n_embd    = 0;
    int32_t pool_n_ids_max = 0;
    int32_t pool_n_tok_max = 0;
    int32_t pool_dev       = -1;      // the device of the groups the pool serves
    std::vector<int32_t> pool_layers; // per layer: handle in the pool, -1 if the pool does not compute it, -2 not registered yet
    std::vector<std::pair<void (*)(void *), void *>> mapped;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type) :
            n_expert_used(model.hparams.n_expert_used_max()), no_alloc(no_alloc), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        {
            const char * env = getenv("LLAMA_MOE_CACHE_DEVICE");
            device_lookup = env == nullptr || atoi(env) != 0;
            device_lookup_forced = env != nullptr && atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_SEED");
            seed_enabled = env == nullptr || atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_SEED_CHECK");
            seed_check = env != nullptr && atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_PREP");
            prefill_prep_enabled = env == nullptr ? seed_enabled : atoi(env) != 0;
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_FILL");
            if (env != nullptr) {
                prefill_fill_frac = std::clamp((float) atof(env), 0.0f, 1.0f);
            }
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_DECAY");
            if (env != nullptr) {
                prefill_decay_hl = std::max(0.0f, (float) atof(env));
            }
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_CRF");
            if (env != nullptr) {
                prefill_crf_scale = std::max(0.0f, (float) atof(env));
            }
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFILL_GLOBAL");
            if (env != nullptr) {
                prefill_global_rank = atoi(env) != 0;
            }
        }
        {
            const char * env = getenv("LLAMA_MOE_CACHE_COLD_CPU_SHARE");
            if (env != nullptr) {
                cold_cpu_share_f = std::clamp((float) atof(env), 0.0f, 1.0f);
            }
        }

        const bool dedupe = llama_moe_cache_dedupe();

        // only cache the layers this context executes
        size_t il_begin = 0;
        size_t il_end   = model.layers.size();
        llama_moe_cache_layer_range(model, ctx_type, il_begin, il_end);
        if (il_begin != 0 || il_end != model.layers.size()) {
            size_t n_skipped = 0;
            size_t skipped_bytes = 0;
            for (size_t il = 0; il < model.layers.size(); ++il) {
                if (il >= il_begin && il < il_end) {
                    continue;
                }
                const auto experts = llama_moe_cache_layer_experts(model.layers[il]);
                if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                    continue;
                }
                n_skipped++;
                for (const ggml_tensor * t : experts) {
                    skipped_bytes += ggml_nbytes(t);
                }
            }
            LLAMA_LOG_INFO("%s: %s context: MoE cache covers layers %zu..%zu, %zu %s layers with %.2f MiB of host experts excluded (LLAMA_MOE_CACHE_SKIP_MTP=0 to disable)\n",
                __func__, ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "MTP" : "target", il_begin, il_end - 1, n_skipped,
                ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "trunk" : "NextN/MTP", skipped_bytes/1024.0/1024.0);
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = il_begin; il < il_end; ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            // a layer that reads the same expert weights as an earlier layer of the group (a looped layer) shares its slots:
            // one cache entry and one upload per expert, its experts are counted once in the host bytes and the budget split
            int32_t owner = (int32_t) il;
            for (size_t j = 0; dedupe && j < it->layers.size() && owner == (int32_t) il; ++j) {
                const int32_t jl = it->layers[j];
                if (layers[jl].owner != jl) {
                    continue;
                }
                const auto ref = llama_moe_cache_layer_experts(model.layers[jl]);
                bool same = true;
                for (size_t ip = 0; ip < experts.size() && same; ++ip) {
                    same = llama_moe_cache_weight_of(experts[ip]) == llama_moe_cache_weight_of(ref[ip]);
                }
                if (same) {
                    owner = jl;
                }
            }
            layers[il].owner = owner;
            it->layers.push_back(il);
            if (owner == (int32_t) il) {
                it->n_owners++;
                it->n_scalar += n_scalar;
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                    it->host_bytes         += bytes;
                    devices[id].host_bytes += bytes;
                }
            } else {
                devices[id].shared = true;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        {
            const char * env = getenv("LLAMA_MOE_CPU_POOL");
            pool_mode = cpu_share > 0.0f && env != nullptr && atoi(env) > 0;
            const char * ov = getenv("LLAMA_MOE_CPU_POOL_OVERLAP");
            pool_overlap = ov == nullptr || atoi(ov) != 0;
            // the pool needs the device lookup of every group (no scaled experts, no trace), on one device, and the CPU backend's
            // pool; otherwise the CPU share keeps the split path (which needs the zero slots below)
            const char * why = nullptr;
            const char * trace_env = getenv("LLAMA_MOE_CACHE_TRACE");
            if (pool_mode && !device_lookup) {
                why = "device lookups are off (LLAMA_MOE_CACHE_DEVICE=0)";
            } else if (pool_mode && trace_env != nullptr && *trace_env != '\0') {
                why = "LLAMA_MOE_CACHE_TRACE records the host lookups";
            }
            int32_t pool_id = -1;
            for (const group & g : groups) {
                if (!pool_mode || why != nullptr) {
                    break;
                }
                const bool scaled = g.n_scalar > 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(),
                        [](const std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT> & rows) { return rows[0] > 0 || rows[1] > 0; });
                if (scaled) {
                    why = "the experts have scales";
                } else if (pool_id >= 0 && g.id != pool_id) {
                    why = "the experts are cached on more than one device";
                }
                pool_id = g.id;
            }
            if (pool_mode && why == nullptr) {
                ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (cpu_dev == nullptr || ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_cpu_expert_pool_api") == nullptr) {
                    why = "the CPU backend has no expert pool";
                } else if (pool_id >= 0 && !pool_ops_supported(devices[pool_id].backend)) {
                    why = "the device has no CPU expert ops";
                }
            }
            if (pool_mode && why != nullptr) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_CPU_POOL: the CPU expert pool is not used (%s), the CPU share uses the split path\n", __func__, why);
                pool_mode = false;
            }
        }
        // the pool path needs no zero slots: the device skips the slots of the CPU (id -1)
        n_zero = cpu_share > 0.0f && !pool_mode ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        cold_cpu_share_q = cold_cpu_share_f >= 1.0f ? cpu_share_q : (uint32_t) std::lround(std::min(cold_cpu_share_f, cpu_share)*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }

        if (device_lookup) {
            const char * reason = nullptr;
            if (n_zero > 0) {
                reason = "misses computed on the CPU (cpu_share > 0)";
            } else if (trace != nullptr) {
                reason = "LLAMA_MOE_CACHE_TRACE records the host lookups";
            }
            size_t n_scaled = 0;
            for (group & g : groups) {
                const bool scaled = g.n_scalar > 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(),
                        [](const std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT> & rows) { return rows[0] > 0 || rows[1] > 0; });
                n_scaled += scaled ? g.layers.size() : 0;
                g.dev_ok = reason == nullptr && !scaled;
            }
            if (reason != nullptr) {
                LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host: %s\n", __func__, reason);
            } else if (n_scaled > 0) {
                LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host for %zu layers with weight or input scales\n", __func__, n_scaled);
            }
        }

        // small ubatches look up and fill the cache within the graph (see build_lookup), but not with a CPU share (the CPU needs the misses)
        // or Hadamard-folded experts, and the trace needs the selected experts on the host
        // LLAMA_MOE_CACHE_IN_GRAPH=0 keeps the lookup of the host for all ubatches
        const char * env_in_graph = getenv("LLAMA_MOE_CACHE_IN_GRAPH");
        // the CPU expert pool takes its share of the misses from either lookup on the device (the CPU plane of each, see build_lookup)
        const bool in_graph = n_zero == 0 && trace == nullptr && model.hdmd.rot.empty() && (env_in_graph == nullptr || atoi(env_in_graph) != 0);

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        size_t n_dev_small = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.n_owners*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            // a bank is one tensor, so it must fit one device allocation; the buft max size is only the allocator's split point
            // (Vulkan: its 1 GiB suballocation block), so larger banks are probed. LLAMA_MOE_CACHE_BANK_MAX_MIB forces a lower limit.
            {
                size_t bank_bytes = 0;
                for (const ggml_tensor * t : g.ref) {
                    bank_bytes = std::max(bank_bytes, t->nb[2]*(size_t) (g.n_slots + n_zero + 1));
                }
                size_t limit = SIZE_MAX;
                if (const char * env = getenv("LLAMA_MOE_CACHE_BANK_MAX_MIB"); env != nullptr && atoll(env) > 0) {
                    limit = (size_t) atoll(env)*1024*1024;
                }
                const size_t block = ggml_backend_buft_get_max_size(d.buft);
                if (!no_alloc && bank_bytes > block && bank_bytes <= limit) {
                    size_t probe = bank_bytes;
                    while (probe > block) {
                        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(d.buft, probe);
                        if (buf != nullptr) {
                            ggml_backend_buffer_free(buf);
                            break;
                        }
                        probe = std::max(block, probe/4*3);
                    }
                    limit = probe;
                }
                const int32_t n_slots_req = g.n_slots;
                if (bank_bytes > limit) {
                    for (const ggml_tensor * t : g.ref) {
                        const int64_t fit = (int64_t) (limit/t->nb[2]) - n_zero - 1;
                        g.n_slots = (int32_t) std::max<int64_t>(0, std::min<int64_t>(g.n_slots, fit));
                    }
                }
                if (g.n_slots < n_slots_req) {
                    LLAMA_LOG_WARN("%s: MoE cache: %d of %d slots for %zu layers (%.0f of %.0f MiB), so each bank fits one %s allocation (%.0f MiB)\n", __func__,
                        g.n_slots, n_slots_req, g.layers.size(), alloc_size(g, g.n_slots)/1024.0/1024.0, alloc_size(g, n_slots_req)/1024.0/1024.0,
                        ggml_backend_buft_name(d.buft), limit/1024.0/1024.0);
                }
            }

            const size_t alignment = ggml_backend_buft_get_alignment(d.buft);
            size_t fixed = 0;
            size_t n_biases = 0;
            for (int32_t il : g.layers) {
                for (const ggml_tensor * t : llama_moe_cache_layer_biases(model.layers[il])) {
                    fixed += GGML_PAD(ggml_nbytes(t), alignment);
                    n_biases++;
                }
            }
            if (g.dev_ok) {
                fixed += GGML_PAD((size_t) n_expert*model.layers.size()*sizeof(int32_t), alignment);
            }
            // padded like the state tensor allocated below
            auto total_size = [&](int32_t n_slots) {
                return alloc_size(g, n_slots) + fixed + (g.dev_ok ? GGML_PAD((8 + 3*(size_t) n_slots)*sizeof(int32_t), alignment) : 0);
            };
            while (g.n_slots > 0 && total_size(g.n_slots) > budget) {
                g.n_slots--;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            // the device lookup evicts with CLOCK from one pool shared by the group's layers, which thrashes when the pool holds
            // little more than one token's experts (Qwen4-35B-A3B on an 8 GB card, 0.9 tokens worth: 2.7% hits vs 43% for the
            // host lookup, decode -22%); from 2 tokens worth on both lookups decode at the same speed
            if (g.dev_ok && !device_lookup_forced &&
                    (int64_t) g.n_slots < LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS*(int64_t) g.layers.size()*n_expert_used) {
                g.dev_ok = false;
                n_dev_small += g.layers.size();
                while (g.n_slots < max_slots && total_size(g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + n_biases + (g.dev_ok ? 2 : 0);
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 5 : 2); // slot maps (1p + 2p) and CPU map
        }
        if (n_dev_small > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: MoE cache lookups stay on the host for %zu layers whose cache holds less than %d tokens worth of experts "
                "(LLAMA_MOE_CACHE_DEVICE=1 to force the device lookup)\n", __func__, n_dev_small, LLAMA_MOE_CACHE_DEVICE_MIN_TOKENS);
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host + 2);
        ctx_views = init_ctx(2);

        scalar_scales.clear();

        if (devices.size() == 1) {
            dma.init(model, devices[0].backend);
            static const bool opt_two_pass = [] {
                const char * v = std::getenv("LLAMA_MOE_CACHE_TWO_PASS");
                return v == nullptr || std::atoi(v) != 0;
            }();
            two_pass_host = opt_two_pass && dma.enabled && dma.general;
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[0].backend));
            if (reg != nullptr) {
                h2d_batch_fn = (down_dma::h2d_batch_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_h2d_batch_async");
            }
        }

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        if (devices.size() == 1) {
            if (ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend))) {
                buft_host = pinned;
            }
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);
        ids_pin = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_I32, 512);
        ggml_format_name(ids_pin, "moe_cache.ids_pin");
        buf_host_size += GGML_PAD(ggml_nbytes(ids_pin), alignment_host);
        act_pin = ggml_new_tensor_1d(ctx_host.get(), GGML_TYPE_F32, 5120 * 16);
        ggml_format_name(act_pin, "moe_cache.act_pin");
        buf_host_size += GGML_PAD(ggml_nbytes(act_pin), alignment_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (l.owner != il) {
                        // the experts of the owner, which comes first in g.layers, and the host scale rows a fill uploads
                        bindings[l.experts[ip]] = bindings.at(layers[l.owner].experts[ip]);
                        l.scales[ip] = layers[l.owner].scales[ip];
                        continue;
                    }
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                for (const ggml_tensor * t : llama_moe_cache_layer_biases(model.layers[il])) {
                    ggml_tensor * copy = ggml_dup_tensor(ctx, t);
                    ggml_format_name(copy, "moe_cache.%s", t->name);
                    resident[t] = copy;
                    devices[g.id].buf_size += GGML_PAD(ggml_nbytes(copy), alignment);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                l.slot_map_2p = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 2, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_2p, "moe_cache.slot_map_2p-%d", il);
                layer_of[l.slot_map_2p] = { il, false, true };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_2p), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true, false };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.slot_map_2p_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 2, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_2p_cpu, "moe_cache.slot_map_2p_cpu-%d", il);
                    layer_of[l.slot_map_2p_cpu] = { il, true, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_2p_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);

            for (const ggml_tensor * t : g.ref) {
                g.expert_bytes += t->nb[2];
            }
            if (g.dev_ok) {
                g.map   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, g.ref[0]->ne[2], model.layers.size());
                g.state = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8 + 3*(int64_t) g.n_slots);
                ggml_format_name(g.map,   "moe_cache.%zu.map",   ig);
                ggml_format_name(g.state, "moe_cache.%zu.state", ig);
                devices[g.id].buf_size += GGML_PAD(ggml_nbytes(g.map), alignment) + GGML_PAD(ggml_nbytes(g.state), alignment);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (const auto & [t, copy] : resident) {
                ggml_backend_tensor_set(copy, t->data, 0, ggml_nbytes(t));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        if (layers[il].owner == il) {
                            g.lru.slot_map[il] = slots; // the layers that share the slots of il upload this map
                        }
                    }
                }
            }
        }

        if (device_lookup && !no_alloc) {
            init_device_lookup(model);
            init_pool(model);
        } else if (device_lookup) {
            for (group & g : groups) {
                g.dev_lookup = g.dev_ok && g.n_slots > 0 && lookup_capable(g);
            }
            for (layer & l : layers) {
                l.host_dev.assign(l.experts.size(), nullptr);
            }
        }

        // a group that both the device lookup and the lookup within the graph can look up uses the lookup within the graph if all the cached
        // layers are on one device: its ClassLRU keeps the repeatedly used experts that CLOCK evicts (a 6.2 GB cache of 13.5 GB of
        // Qwen4-35B-A3B experts on PCIe 3: about half the misses), and the cached experts are computed while the missing ones are copied.
        // Ubatches of 9 to max_batch tokens then look up on the host.
        // LLAMA_MOE_CACHE_PREFER_IN_GRAPH=0 or LLAMA_MOE_CACHE_DEVICE=1 keeps the device lookup
        bool prefer_in_graph = in_graph && !device_lookup_forced;
        if (prefer_in_graph) {
            const char * env = getenv("LLAMA_MOE_CACHE_PREFER_IN_GRAPH");
            prefer_in_graph = env == nullptr || atoi(env) != 0;
        }
        if (prefer_in_graph) {
            int32_t id = -1;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                if (id >= 0 && g.id != id) {
                    prefer_in_graph = false;
                    break;
                }
                id = g.id;
            }
        }
        size_t n_preferred = 0;

        const auto mappings = no_alloc ? std::vector<llama_model::mapping>{} : model.get_mappings();
        const size_t mem_before = no_alloc ? 0 : llama_moe_cache_mem_available();
        size_t newly_pinned = 0;
        if (!no_alloc) {
            // pin the mmap'd host experts that fit in the pin budget before supports_in_graph() so their uploads use fast DMA (and in-graph fill if supported)
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }
        }

        // the state on the device, for the groups that the device can look up: per-expert scales are not in memory that it reads
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            // a group that the device lookup (GGML_OP_MOE_CACHE_LOOKUP, see init_device_lookup) looks up is not looked up within the graph:
            // one state of the cache on the device per group, and the device lookup also covers ubatches of up to max_batch tokens
            // unless the lookup within the graph is preferred (see prefer_in_graph) and supported, then that group drops the device lookup
            if (g.dev_lookup && !prefer_in_graph) {
                continue;
            }
            if (!in_graph || g.n_slots == 0 || std::any_of(g.scale_rows.begin(), g.scale_rows.end(), [](const auto & rows) { return rows[0] > 0 || rows[1] > 0; })) {
                continue;
            }
            const int64_t n_expert = g.ref[0]->ne[2];
            const int64_t n_layer  = layers.size();
            const int64_t n_log    = max_in_graph*n_expert_used; // selected experts of a lookup
            ggml_context * ctx = (g.dev.ctx = init_ctx(6)).get();
            g.dev.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
            g.dev.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4*g.n_slots + 2*moe_cache_lru::n_class + 4 + 2*n_log);
            g.dev.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
            g.dev.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
            g.dev.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
            g.dev.decay    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, moe_cache_lru::n_decay + moe_cache_lru::n_class);
            for (const auto & [t, name] : { std::pair { g.dev.map, "map" }, { g.dev.lru, "lru" }, { g.dev.crf, "crf" },
                    { g.dev.last_use, "last_use" }, { g.dev.clock, "clock" }, { g.dev.decay, "decay" } }) {
                ggml_format_name(t, "moe_cache.%zu.%s", ig, name);
            }
            if (!supports_in_graph(g)) {
                g.dev = {};
                continue;
            }
            device & d = devices[g.id];
            g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, no_alloc, "MoE cache state");
            g.dev.ok  = true;
            if (g.dev_lookup) {
                g.dev_lookup = false;
                n_preferred += g.layers.size();
            }
            if (no_alloc) {
                d.buf_size += ggml_backend_alloc_ctx_tensors_from_buft_size(g.dev.ctx.get(), d.buft);
            } else {
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                d.buf_size += ggml_backend_buffer_get_size(g.dev.buf.get());
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
            }
            ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            LLAMA_LOG_INFO("%s: %zu layers: ubatches of up to %d tokens look up and fill the cache within the graph\n", __func__, g.layers.size(), (int) max_in_graph);
        }

        if (n_preferred > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: %zu layers use the lookup within the graph instead of the device lookup (LLAMA_MOE_CACHE_PREFER_IN_GRAPH=0 to disable)\n",
                __func__, n_preferred);
        }

        // Initialize opt-in CPU cross-layer predictor (LLAMA_MOE_CPU_PF=1) with background worker
        cpu_pf.init(model, [this](const cpu_predictor::job & j) {
            if (j.budget <= 0 || j.il < 0 || j.il + 1 >= (int32_t) layers.size()) return;
            const layer & nl = layers[j.il + 1];
            if (nl.ig < 0 || nl.owner < 0 || nl.experts.empty()) return;
            group & ng = groups[nl.ig];
            const int32_t * next_slots = ng.lru.slot_map[nl.owner];
            const float   * next_crf   = ng.lru.crf.data() + (size_t) nl.owner * ng.lru.n_expert;
            static thread_local std::vector<int32_t> pred_exps;
            const int32_t rank_ovr = (j.budget == 1 && cpu_pf.tight_rank >= 0) ? cpu_pf.tight_rank : cpu_pf.max_rank;
            cpu_pf.predict(j.il, cpu_pf.act_copy.data(), j.n_tok, next_slots, ng.lru.n_slots, next_crf, pred_exps, rank_ovr, j.budget);
            int32_t n_staged = 0;
            size_t pf_bytes = 0;
            auto stage_target = [&](const layer & tl, group & tg, const std::vector<int32_t> & exps, int32_t lim, int32_t preserve_owner, bool is_l2) {
                if (lim <= 0 || tg.lru.n_pf_reserved <= 0 || exps.empty()) return 0;
                for (size_t ip = 0; ip < tl.experts.size(); ++ip) {
                    if (reader && !pins.has(tl.experts[ip])) return 0;
                }
                int32_t done = 0;
                for (int32_t ex : exps) {
                    if (done >= lim) break;
                    bool already_held = false;
                    for (int32_t p = 0; p < tg.lru.n_pf_reserved; ++p) {
                        if (tg.lru.pf_held[p].first == tl.owner && tg.lru.pf_held[p].second == ex) {
                            already_held = true;
                            break;
                        }
                    }
                    if (already_held) continue;
                    int32_t pick = -1;
                    for (int32_t p = 0; p < tg.lru.n_pf_reserved; ++p) {
                        if (tg.lru.pf_held[p].first < 0) { pick = p; break; }
                    }
                    if (pick < 0) {
                        for (int32_t p = 0; p < tg.lru.n_pf_reserved; ++p) {
                            const int32_t held_il = tg.lru.pf_held[p].first;
                            if (held_il != tl.owner && held_il != preserve_owner) { pick = p; break; }
                        }
                    }
                    if (pick < 0) break;
                    const int32_t slot = tg.lru.pf_slots[pick];
                    tg.lru.pf_held[pick] = { tl.owner, ex };
                    for (size_t ip = 0; ip < tl.experts.size(); ++ip) {
                        const ggml_tensor * w = tl.experts[ip];
                        ggml_tensor * bank = tg.banks[ip];
                        const size_t expert_size = w->nb[2];
                        const uint8_t * psrc = (const uint8_t *) w->data + (size_t) ex * expert_size;
                        if (next_pf.count < next_layer_prefetch::max_parts) {
                            next_pf.parts[next_pf.count++] = { bank, psrc, (size_t) slot * expert_size, expert_size };
                            pf_bytes += expert_size;
                        }
                    }
                    cpu_pf.tot_preds++;
                    if (is_l2) cpu_pf.tot_l2_preds++;
                    done++;
                }
                return done;
            };
            if ((cpu_pf.mode & 1) && ng.lru.n_pf_reserved > 0) {
                n_staged += stage_target(nl, ng, pred_exps, j.budget, nl.owner, false);
                // Optional hybrid L-2 (r==0, ~80% prec) when L-1 leaves spare budget
                const int32_t rem = j.budget - n_staged;
                const bool allow_l2 = (cpu_pf.l2_mode == 1 && j.n_fills == 0) || (cpu_pf.l2_mode >= 2);
                if (allow_l2 && rem > 0 && j.il + 2 < (int32_t) layers.size() &&
                        (size_t) j.il < cpu_pf.norm_ratio.size() && !cpu_pf.norm_ratio[j.il].empty()) {
                    const layer & nl2 = layers[j.il + 2];
                    if (nl2.ig >= 0 && nl2.owner >= 0 && !nl2.experts.empty()) {
                        group & ng2 = groups[nl2.ig];
                        const int32_t nd = cpu_pf.n_embd;
                        static thread_local std::vector<float> act_l2;
                        if ((int32_t) act_l2.size() < j.n_tok * nd) act_l2.resize((size_t) j.n_tok * nd);
                        const float * nr = cpu_pf.norm_ratio[j.il].data();
                        for (int32_t t = 0; t < j.n_tok; ++t) {
                            const float * src = cpu_pf.act_copy.data() + (size_t) t * nd;
                            float * dst = act_l2.data() + (size_t) t * nd;
                            for (int32_t k = 0; k < nd; ++k) dst[k] = src[k] * nr[k];
                        }
                        static thread_local std::vector<int32_t> pred_l2;
                        const int32_t * slots2 = ng2.lru.slot_map[nl2.owner];
                        const float   * crf2   = ng2.lru.crf.data() + (size_t) nl2.owner * ng2.lru.n_expert;
                        cpu_pf.predict(j.il + 1, act_l2.data(), j.n_tok, slots2, ng2.lru.n_slots, crf2, pred_l2, 0, rem);
                        n_staged += stage_target(nl2, ng2, pred_l2, rem, nl.owner, true);
                    }
                }
                if (n_staged > 0) {
                    next_pf.total_experts += (size_t) n_staged;
                    next_pf.total_bytes   += pf_bytes;
                    if (next_pf.count > 0) {
                        next_pf.submit_on_queue(dma, j.had_dma, h2d_batch_fn);
                    }
                }
            }
            if ((cpu_pf.mode & 2) && !pred_exps.empty()) {
#if defined(__AVX512F__) || defined(__AVX2__) || defined(_MSC_VER)
                for (int32_t ex : pred_exps) {
                    for (size_t ip = 0; ip < nl.experts.size(); ++ip) {
                        const ggml_tensor * w = nl.experts[ip];
                        const size_t expert_size = w->nb[2];
                        const char * p = (const char *) w->data + (size_t) ex * expert_size;
                        for (size_t off = 0; off < expert_size; off += 64) {
                            _mm_prefetch(p + off, _MM_HINT_T2);
                        }
                    }
                }
#endif
            }
        });
        if (cpu_pf.enabled && (cpu_pf.mode & 1) && cpu_pf.n_pf_slots > 0) {
            for (group & g : groups) {
                g.lru.reserve_pf(cpu_pf.n_pf_slots);
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            size_t n_visits = 0;
            size_t n_owners = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2d layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.n_owners, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.n_owners*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    n_visits += g.layers.size();
                    n_owners += g.n_owners;
                }
            }
            if (d.shared) {
                LLAMA_LOG_INFO("%s: %zu layers read the experts of %zu layers, one cache entry per expert (LLAMA_MOE_CACHE_DEDUPE=0 to disable)\n",
                    __func__, n_visits, n_owners);
            }
        }

        if (!no_alloc) {
            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", or "MCT2" if some layers share the experts of another layer, then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32; MCT2: u32 layer and u32 owner, the layer whose slots it shares),
    //            f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        const bool shared = std::any_of(devices.begin(), devices.end(), [](const device & d) { return d.shared; });
        fwrite(shared ? "MCT2" : "MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
                if (shared) {
                    u32(layers[il].owner);
                }
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        for (group & g : groups) {
            download(g);
        }
        log_stats();
        free_pool();
        for (const auto & [unmap, buf] : mapped) {
            unmap(buf);
        }
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    using host_map_t   = void * (*)(ggml_backend_dev_t, void *, size_t, bool *);
    using host_unmap_t = void (*)(void *);

    bool lookup_capable(const group & g) const {
        ggml_backend_t backend = devices[g.id].backend;
        if (!llama_moe_cache_device_lookup_supported(ggml_backend_get_device(backend))) {
            return false;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ 4*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        const int64_t n_tokens = std::max<int64_t>(1, std::min<int64_t>(max_batch, g.n_slots/n_expert_used));
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, n_tokens);
        std::vector<const void *> host(g.banks.size(), nullptr);
        std::vector<ggml_tensor *> banks = g.banks;
        ggml_tensor * op = ggml_moe_cache_lookup(ctx.get(), ids, g.map, g.state, banks.data(), host.data(), (int) banks.size(), g.layers[0]);
        return ggml_backend_supports_op(backend, op);
    }

    // read-only file mappings often cannot be mapped for the device lookup (ROCm: userptr is always writable; CUDA: needs cudaHostRegisterReadOnly), so they are copied
    bool materialize_mapped(const llama_model & model, const group & g, ggml_backend_t backend) {
        const char * env = getenv("LLAMA_MOE_CACHE_MATERIALIZE");
        if (env != nullptr && atoi(env) == 0) {
            return false;
        }
        std::vector<ggml_tensor *> tensors;
        std::set<ggml_tensor *> seen;
        uint64_t need = 0;
        for (int32_t il : g.layers) {
            for (ggml_tensor * t : layers[il].experts) {
                if (llama_moe_cache_is_mapped_file(t->buffer) && seen.insert(t).second) {
                    tensors.push_back(t);
                    need += ggml_nbytes(t);
                }
            }
        }
        if (tensors.empty()) {
            return false;
        }
        const uint64_t avail  = llama_moe_cache_available_memory();
        const uint64_t margin = std::max<uint64_t>(UINT64_C(2) << 30, need/16);
        if (avail > 0 && need + margin > avail) {
            LLAMA_LOG_WARN("%s: %s: %.0f MiB of memory-mapped host experts do not fit in the %.0f MiB of system memory available (less a %.0f MiB margin), not copied\n",
                __func__, ggml_backend_name(backend), need/1048576.0, avail/1048576.0, margin/1048576.0);
            return false;
        }
        const int64_t t_start = ggml_time_us();
        ggml_backend_buffer_t buf = llama_moe_cache_materialize_mapped(tensors.data(), tensors.size());
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: %s: failed to allocate %.0f MiB of host memory for the memory-mapped host experts\n", __func__, ggml_backend_name(backend), need/1048576.0);
            return false;
        }
        model.adopt_buffer(ggml_backend_buffer_ptr(buf));
        LLAMA_LOG_INFO("%s: %s: the memory-mapped host experts of %zu layers cannot be mapped for the device lookup, copied %.0f MiB of them into host memory in %.1f s (LLAMA_MOE_CACHE_MATERIALIZE=0 to disable)\n",
            __func__, ggml_backend_name(backend), g.layers.size(), need/1048576.0, (ggml_time_us() - t_start)/1e6);
        return true;
    }

    void init_device_lookup(const llama_model & model) {

        // device pointer of each mapped host buffer, per device (the device address of a host buffer may differ between devices)
        std::map<std::pair<ggml_backend_dev_t, ggml_backend_buffer_t>, uint8_t *> dev_base;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0 || !g.dev_ok) {
                continue;
            }
            ggml_backend_t backend = devices[g.id].backend;
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (!lookup_capable(g)) {
                continue;
            }
            {
                std::vector<const void *> data;
                for (int32_t il : g.layers) {
                    data.push_back(layers[il].experts[0]->data);
                }
                std::sort(data.begin(), data.end());
                if (std::adjacent_find(data.begin(), data.end()) != data.end()) {
                    LLAMA_LOG_INFO("%s: %s: some of %zu layers read the same experts, the MoE cache uses host lookups for them\n",
                        __func__, ggml_backend_name(backend), g.layers.size());
                    continue;
                }
            }
            auto host_map   = (host_map_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_map");
            auto host_unmap = (host_unmap_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_unmap");

            std::vector<std::vector<const void *>> host_dev;
            auto map_group = [&]() -> bool {
                const size_t n_mapped = mapped.size();
                std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_t>> added;

                bool ok = true;
                host_dev.assign(g.layers.size(), {});
                for (size_t i = 0; i < g.layers.size() && ok; ++i) {
                    for (const ggml_tensor * t : layers[g.layers[i]].experts) {
                        auto it = dev_base.find({ dev, t->buffer });
                        if (it == dev_base.end()) {
                            void * base = ggml_backend_buffer_get_base(t->buffer);
                            bool registered = false;
                            void * dev_ptr = host_map(dev, base, ggml_backend_buffer_get_size(t->buffer), &registered);
                            if (registered) {
                                mapped.emplace_back(host_unmap, base);
                                added.emplace_back(dev, t->buffer);
                            }
                            it = dev_base.emplace(std::make_pair(dev, t->buffer), (uint8_t *) dev_ptr).first;
                        }
                        if (it->second == nullptr) {
                            ok = false;
                            break;
                        }
                        host_dev[i].push_back(it->second + ((const uint8_t *) t->data - (const uint8_t *) ggml_backend_buffer_get_base(t->buffer)));
                    }
                }
                if (!ok) {
                    for (size_t i = n_mapped; i < mapped.size(); ++i) {
                        mapped[i].first(mapped[i].second);
                    }
                    mapped.resize(n_mapped);
                    for (const auto & key : added) {
                        dev_base.erase(key);
                    }
                }
                return ok;
            };

            bool ok = map_group();
            if (!ok && materialize_mapped(model, g, backend)) {
                ok = map_group();
            }
            if (!ok) {
                LLAMA_LOG_WARN("%s: %s cannot map the host experts (pageable or memory-mapped), the MoE cache uses host lookups for %zu layers\n",
                    __func__, ggml_backend_name(backend), g.layers.size());
                continue;
            }
            for (size_t i = 0; i < g.layers.size(); ++i) {
                layers[g.layers[i]].host_dev = std::move(host_dev[i]);
            }
            g.dev_lookup = true;
            LLAMA_LOG_INFO("%s: %s: MoE cache lookups of small batches run on the device for %zu layers (LLAMA_MOE_CACHE_DEVICE=0 to disable)\n",
                __func__, ggml_backend_name(backend), g.layers.size());
        }
    }

    bool use_device(const group & g, int64_t n_tokens) const {
        return g.dev_lookup && g.n_slots > 0 && n_tokens > 0 && n_tokens <= max_batch &&
            std::min<int64_t>(n_tokens*n_expert_used, g.ref[0]->ne[2]) <= g.n_slots;
    }

    bool use_device(int32_t il, int64_t n_ubatch) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        return use_device(groups[layers[il].ig], n_ubatch);
    }

    ggml_tensor * lookup(ggml_context * ctx, int32_t il, ggml_tensor * ids, int64_t n_ubatch) const {
        if (!use_device(il, n_ubatch)) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (ids->ne[1] > n_ubatch || ids->ne[0] > n_expert_used || l.host_dev.size() != g.banks.size()) {
            return nullptr;
        }
        std::vector<ggml_tensor *> banks = g.banks;
        std::vector<const void *>  host  = l.host_dev;
        return ggml_moe_cache_lookup(ctx, ids, g.map, g.state, banks.data(), host.data(), (int) banks.size(), il);
    }

    static constexpr int64_t n_hdr = 8;

    // whether the device runs the ops of the CPU expert pool (send, receive), asked with a small graph that is never computed
    static bool pool_ops_supported(ggml_backend_t be) {
        ggml_init_params ip = { 16*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (ctx == nullptr) {
            return false;
        }
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);
        ggml_tensor * lk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 5);
        ggml_tensor * e  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 1);
        auto set_params = [](ggml_tensor * t) {
            const int64_t addr = 64; // any non-null address: the op is not computed
            memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + 0], &addr, sizeof(addr));
            t->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 0;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 3] = 2;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 4] = 1;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 8;
        };
        ggml_tensor * send_args[2] = { x, lk };
        ggml_tensor * send = ggml_custom_4d(ctx, GGML_TYPE_I32, 4, 1, 1, 1, send_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_cpu_experts_send"));
        set_params(send);
        ggml_tensor * recv_args[3] = { e, send, lk };
        ggml_tensor * recv = ggml_custom_4d(ctx, GGML_TYPE_F32, 64, 2, 1, 1, recv_args, 3, nullptr, 1, const_cast<char *>("ggml_internal_cpu_experts_recv"));
        set_params(recv);
        const bool ok = ggml_backend_supports_op(be, send) && ggml_backend_supports_op(be, recv);
        ggml_free(ctx);
        return ok;
    }

    void init_pool(const llama_model & model) {
        if (!pool_mode) {
            return;
        }
        auto off = [&](const char * why) {
            LLAMA_LOG_WARN("%s: the CPU expert pool is not used: %s; the misses are copied to the cache\n", __func__, why);
        };
        int32_t id = -1;
        for (const group & g : groups) {
            if (g.n_slots == 0 || !g.dev_lookup) {
                continue;
            }
            if (id >= 0 && id != g.id) {
                off("the device lookups are on more than one device");
                return;
            }
            id = g.id;
        }
        if (id < 0) {
            off("no layer group has device lookups");
            return;
        }
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto api_fn = cpu_dev ? (ggml_cpu_expert_pool_api_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu_dev), "ggml_cpu_expert_pool_api") : nullptr;
        pool_api = api_fn ? api_fn(GGML_CPU_EXPERT_POOL_VERSION) : nullptr;
        if (pool_api == nullptr) {
            off("the CPU backend has no expert pool");
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        auto host_map = (host_map_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_host_map");
        if (host_buft == nullptr || host_map == nullptr) {
            off("the device has no host memory that it reads");
            return;
        }
        pool_n_embd    = model.hparams.n_embd;
        pool_n_ids_max = n_expert_used;
        {
            const char * env = getenv("LLAMA_MOE_CPU_POOL_MAX_TOKENS");
            pool_n_tok_max = (int32_t) std::clamp<int64_t>(env ? atoi(env) : 8, 1, max_batch);
        }
        for (const group & g : groups) {
            if (g.n_slots > 0 && g.dev_lookup) {
                for (const ggml_tensor * t : g.ref) {
                    // the input and output rows of the experts are n_embd wide
                    if (t->ne[0] != pool_n_embd && t->ne[1] != pool_n_embd) {
                        off("experts whose rows are not n_embd wide");
                        return;
                    }
                }
            }
        }
        const size_t size = ggml_cpu_expert_mb_size(pool_n_embd, pool_n_ids_max, pool_n_tok_max);
        pool_mb_buf = ggml_backend_buft_alloc_buffer(host_buft, size);
        if (pool_mb_buf == nullptr) {
            off("cannot allocate the mailbox");
            return;
        }
        pool_mb = (char *) ggml_backend_buffer_get_base(pool_mb_buf);
        memset(pool_mb, 0, size);
        bool registered = false;
        pool_mb_dev = (char *) host_map(dev, pool_mb, size, &registered);
        if (registered) {
            pool_unmap = (host_unmap_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_host_unmap");
        }
        if (pool_mb_dev == nullptr) {
            free_pool();
            off("the device cannot map the mailbox");
            return;
        }
        const char * env_threads = getenv("LLAMA_MOE_CPU_POOL_THREADS");
        pool = pool_api->acquire(env_threads ? atoi(env_threads) : 0);
        pool_channel = pool ? pool_api->add_channel(pool, pool_mb, size, pool_n_embd, pool_n_ids_max, pool_n_tok_max) : -1;
        if (pool_channel < 0) {
            free_pool();
            off("no free channel in the pool");
            return;
        }
        pool_dev = id;
        pool_layers.assign(layers.size(), -2);
        LLAMA_LOG_INFO("%s: CPU expert pool: %.0f%% of the misses of batches of up to %d tokens are computed on the CPU once the cache is full\n",
            __func__, 100.0*cpu_share, pool_n_tok_max);
    }

    void free_pool() {
        if (pool != nullptr) {
            ggml_cpu_expert_pool_stats st = {};
            pool_api->get_stats(pool, &st);
            if (st.n_jobs > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: CPU expert pool: %lld jobs, %lld experts x tokens, %.1f us per job, %lld after the spin window, %d workers\n",
                    (long long) st.n_jobs, (long long) st.n_experts, (double) st.t_job_us/st.n_jobs, (long long) st.n_wake, st.n_threads);
            }
            if (pool_channel >= 0) {
                pool_api->remove_channel(pool, pool_channel);
            }
            pool_api->release(pool);
        }
        pool = nullptr;
        pool_channel = -1;
        if (pool_unmap != nullptr) {
            pool_unmap(pool_mb);
            pool_unmap = nullptr;
        }
        if (pool_mb_buf != nullptr) {
            ggml_backend_buffer_free(pool_mb_buf);
            pool_mb_buf = nullptr;
        }
    }

    // the pool handle of layer il for this graph, -1 if the pool does not compute its misses
    int32_t pool_layer(const llm_graph_context & gctx, const llama_moe_cache_layer & layer) {
        const int32_t il = layer.il;
        if (pool == nullptr || il < 0 || il >= (int32_t) pool_layers.size() || layers[il].ig < 0 || groups[layers[il].ig].id != pool_dev) {
            return -1;
        }
        if (layer.glu < 0 || layer.biases || layer.weight_before_ffn || !gctx.loras->empty()) {
            if (!pool_warned_layer) {
                pool_warned_layer = true;
                LLAMA_LOG_WARN("%s: the CPU expert pool does not compute layer %d (%s), its misses are copied to the cache\n", __func__, il,
                    layer.glu < 0 ? "activation" : layer.biases ? "expert biases" : layer.weight_before_ffn ? "weights before the FFN" : "LoRA");
            }
            return -1;
        }
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            // rotated experts are computed differently, repacked ones have another layout
            if (w != nullptr && ((gctx.hdmd != nullptr && gctx.hdmd->rot.count(w) > 0) || w->extra != nullptr || w->buffer == nullptr ||
                    !ggml_backend_buffer_is_host(w->buffer))) {
                return -1;
            }
        }
        if (pool_layers[il] == -2) {
            const ggml_cpu_expert_layer pl = { layer.gate_exps, layer.up_exps, layer.gate_up_exps, layer.down_exps, layer.glu };
            pool_layers[il] = pool_api->add_layer(pool, pool_channel, &pl);
            if (pool_layers[il] < 0) {
                LLAMA_LOG_WARN("%s: the CPU expert pool cannot compute the experts of layer %d (types %s/%s), their misses are copied\n", __func__, il,
                    ggml_type_name((layer.gate_up_exps ? layer.gate_up_exps : layer.gate_exps)->type), ggml_type_name(layer.down_exps->type));
            }
        }
        return pool_layers[il];
    }

    // the device lookup with a CPU share (see ggml_internal_moe_cache_lookup_cpu in ggml-cuda/moe-cache.cu): I32 [n_ids, 4*n_tokens + 1]
    ggml_tensor * lookup_pool(ggml_context * ctx, int32_t il, ggml_tensor * ids, int64_t n_ubatch) const {
        if (!use_device(il, n_ubatch)) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (ids->ne[1] > n_ubatch || ids->ne[0] > n_expert_used || l.host_dev.size() != g.banks.size() || g.banks.size() > 4) {
            return nullptr;
        }
        ggml_tensor * args[7] = { ids, g.map, g.state };
        for (size_t b = 0; b < g.banks.size(); ++b) {
            args[3 + b] = g.banks[b];
        }
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0], 4*ids->ne[1] + 1, 1, 1, args, 3 + (int) g.banks.size(), nullptr, 1,
            const_cast<char *>("ggml_internal_moe_cache_lookup_cpu"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) g.banks.size();
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) std::min<uint32_t>(cpu_share_q, 65536);
        const void * const * host = l.host_dev.data();
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 3], &host, sizeof(host));
        // the send of the CPU slots launches the copy of the other misses, so that the two overlap
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = pool_overlap ? 1 : 0;
        return res;
    }

    // send the CPU slots of a pool lookup to the pool, compute the device's experts, add the rows of the CPU
    ggml_tensor * build_pool_experts(const llm_graph_context & gctx, const llama_moe_cache_lookup & lookup, ggml_tensor * cur, ggml_tensor * selected_experts,
            llama_moe_cache_build_experts_t build, void * user_data) const {
        ggml_context * ctx = gctx.ctx0;
        ggml_tensor * lk = lookup.pool_lookup;
        const int64_t ne0   = lk->ne[0];
        const int64_t n_ids = ne0*((lk->ne[1] - 1)/4);
        // the lookup within the graph has its CPU plane after four planes of n_ids, the device lookup after three and a row
        const bool    in_graph = lookup.pool_cpu_off >= 0;
        const int32_t cpu_off  = in_graph ? lookup.pool_cpu_off : (int32_t) (3*n_ids + ne0);
        auto set_params = [&](ggml_tensor * t, int32_t layer_handle) {
            const int64_t addr = (int64_t) (intptr_t) pool_mb_dev;
            memcpy(&t->op_params[GGML_INTERNAL_OP_PARAMS + 0], &addr, sizeof(addr));
            t->op_params[GGML_INTERNAL_OP_PARAMS + 2] = layer_handle;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 3] = pool_n_ids_max;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 4] = pool_n_tok_max;
            t->op_params[GGML_INTERNAL_OP_PARAMS + 5] = cpu_off;
        };
        ggml_backend_t be = backend(lookup.il);

        ggml_tensor * x = ggml_is_contiguous(cur) ? cur : ggml_cont(ctx, cur);
        const layer & l = layers[lookup.il];
        const group & g = groups[l.ig];
        ggml_tensor * send_args[6] = { x, lk };
        int n_send_args = 2;
        if (pool_overlap && !in_graph) {
            for (ggml_tensor * bank : g.banks) {
                send_args[n_send_args++] = bank;
            }
        }
        const int64_t n_slots = lookup.slots->ne[0]*lookup.slots->ne[1];
        ggml_tensor * send = ggml_custom_4d(ctx, GGML_TYPE_I32, 2 + n_slots, 1, 1, 1, send_args, n_send_args, nullptr, 1,
            const_cast<char *>("ggml_internal_cpu_experts_send"));
        set_params(send, lookup.pool_layer);
        if (pool_overlap && !in_graph) {
            const void * const * host = l.host_dev.data();
            memcpy(&send->op_params[GGML_INTERNAL_OP_PARAMS + 6], &host, sizeof(host));
        }
        GGML_ASSERT(ggml_backend_supports_op(be, send));
        ggml_backend_sched_set_tensor_backend(gctx.sched, send, be);
        gctx.cb(send, "ffn_moe_cpu_send", lookup.il);
        // first, so that the host computes its experts while the device computes the others
        ggml_build_forward_expand(gctx.gf, send);

        // the slots as copied by the send: the device's experts come after it (and after the copy of their weights)
        // (within the graph: the slots after the copies, the copies run on side streams next to the send)
        ggml_tensor * slots = in_graph ? lookup.slots :
            ggml_view_2d(ctx, send, lookup.slots->ne[0], lookup.slots->ne[1], lookup.slots->ne[0]*sizeof(int32_t), 2*sizeof(int32_t));
        ggml_tensor * experts = build(cur, selected_experts, slots, true, user_data);
        ggml_build_forward_expand(gctx.gf, experts);

        ggml_tensor * recv_args[3] = { experts, send, lk };
        ggml_tensor * recv = ggml_custom_4d(ctx, GGML_TYPE_F32, experts->ne[0], experts->ne[1], experts->ne[2], experts->ne[3], recv_args, 3, nullptr, 1,
            const_cast<char *>("ggml_internal_cpu_experts_recv"));
        set_params(recv, lookup.pool_layer);
        GGML_ASSERT(ggml_backend_supports_op(be, recv));
        ggml_backend_sched_set_tensor_backend(gctx.sched, recv, be);
        gctx.cb(recv, "ffn_moe_cpu_recv", lookup.il);
        return recv;
    }

    void upload_lookup(group & g) {
        ggml_backend_t backend = devices[g.id].backend;
        ggml_backend_synchronize(backend);

        const int64_t n_expert = g.ref[0]->ne[2];
        std::vector<int32_t> row(n_expert);
        for (int32_t il : g.layers) {
            const int32_t * slots = g.lru.slot_map[il];
            for (int64_t e = 0; e < n_expert; ++e) {
                row[e] = slots[e] < g.n_slots ? slots[e] : -1;
            }
            ggml_backend_tensor_set(g.map, row.data(), il*n_expert*sizeof(int32_t), n_expert*sizeof(int32_t));
        }
        const int32_t hdr[2] = { 0, 0 };
        ggml_backend_tensor_set(g.state, hdr, 0, sizeof(hdr));
        // the device lookup with a CPU share copies every miss until all slots are filled ([6]), [7] carries the share
        const int32_t filled[2] = { (int32_t) std::count_if(g.lru.key_of.begin(), g.lru.key_of.end(), [&](int32_t k) { return k >= 0; }), 0 };
        ggml_backend_tensor_set(g.state, filled, 6*sizeof(int32_t), sizeof(filled));
        std::vector<int32_t> buf(3*(size_t) g.n_slots, 0);
        std::copy(g.lru.key_of.begin(), g.lru.key_of.end(), buf.begin());
        ggml_backend_tensor_set(g.state, buf.data(), n_hdr*sizeof(int32_t), buf.size()*sizeof(int32_t));

        g.dev_gen    = g.gen;
        g.dev_tokens = 0;
    }

    void download_lookup(group & g) {
        ggml_backend_synchronize(devices[g.id].backend);

        std::vector<int32_t> buf(2*(size_t) g.n_slots);
        ggml_backend_tensor_get(g.state, buf.data(), n_hdr*sizeof(int32_t), buf.size()*sizeof(int32_t));
        g.lru.load(g.layers, buf.data(), buf.data() + g.n_slots, g.dev_tokens);

        g.gen++;
        g.dev_gen    = g.gen;
        g.dev_newer  = false;
        g.dev_tokens = 0;
    }

    void prepare(int64_t n_tokens) {
        if (pool != nullptr && n_tokens <= pool_n_tok_max) {
            pool_api->kick(pool);
            // LLAMA_MOE_CPU_POOL_STATS=N: log the pool counters every N small batches
            static const int64_t stats_every = [] { const char * e = getenv("LLAMA_MOE_CPU_POOL_STATS"); return e != nullptr ? atoll(e) : 0; }();
            if (stats_every > 0 && ++pool_n_prepare % stats_every == 0) {
                ggml_cpu_expert_pool_stats st = {};
                pool_api->get_stats(pool, &st);
                // a warning, so that servers that hide info logs show the counters that were asked for
                LLAMA_LOG_WARN("llama_moe_cache: CPU expert pool: %lld jobs, %lld experts x tokens, %.1f us per job, %lld after the spin window, %d workers\n",
                    (long long) st.n_jobs, (long long) st.n_experts, st.n_jobs > 0 ? (double) st.t_job_us/st.n_jobs : 0.0, (long long) st.n_wake, st.n_threads);
            }
        }
        for (group & g : groups) {
            if (g.n_slots == 0 || !g.dev_lookup) {
                continue;
            }
            if (use_device(g, n_tokens)) {
                if (g.dev_gen != g.gen) {
                    GGML_ASSERT(!g.dev_newer);
                    upload_lookup(g);
                }
                g.dev_newer   = true;
                g.dev_tokens += n_tokens;
            } else if (g.dev_newer) {
                download_lookup(g);
            }
        }
    }

    // the lookup of the selected experts of a layer of group g in the state on the device, which the device updates: I32 [n_ids, 4]
    // the slot of each selected expert, the expert to copy to that slot (-1 if it is cached),
    // the slots of the cached experts (-1 for the others) and the slots of the copied experts (-1 for the others)
    // cpu_q >= 0: the CPU share of the misses in 1/65536 once the cache is full, a fifth plane has the experts that the CPU computes
    ggml_tensor * build_assign(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * ids, int32_t cpu_q = -1) const {
        ggml_tensor * args[] = { ids, g.dev.map, g.dev.lru, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, ggml_nelements(ids), cpu_q >= 0 ? 5 : 4, 1, 1, args, 7, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_assign"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = cpu_q >= 0 ? std::min<int32_t>(cpu_q, 65536) + 1 : 0;
        return res;
    }

    // the part of build_assign that the slots do not need (the lists of the cached experts, the clock, the counters), in place on the lists
    ggml_tensor * build_book(ggml_context * ctx, const group & g, int32_t il, ggml_tensor * assign) const {
        ggml_tensor * args[] = { assign, g.dev.crf, g.dev.last_use, g.dev.clock, g.dev.decay };
        ggml_tensor * res = ggml_custom_inplace(ctx, g.dev.lru, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 0] = il;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 1] = g.n_slots;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = moe_cache_lru::n_class;
        return res;
    }

    // the device copies the experts that build_assign found missing from the host memory of w to the cached experts of w
    // the result is assign, in place: a matmul that takes its slots from the result follows the copy
    ggml_tensor * build_fill(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * cached, ggml_tensor * assign) const {
        ggml_tensor * res = ggml_custom_inplace(ctx, assign, &cached, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) w->data;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 2; // the experts are the rows
        return res;
    }

    // true if the device of group g computes the lookup and reads the host experts of all its layers
    bool supports_in_graph(const group & g) const {
        size_t n_tensors = 4;
        for (int32_t il : g.layers) {
            n_tensors += layers[il].experts.size();
        }
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        ggml_backend_t backend = devices[g.id].backend;

        // the fill op reads the host experts at their host address (none if the model has no data), so they must be in host memory of the device
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft_host == nullptr) {
            return false;
        }

        ggml_tensor * ids    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_expert_used, 1);
        ggml_tensor * assign = build_assign(ctx.get(), g, g.layers.front(), ids);
        if (!ggml_backend_supports_op(backend, assign) || !ggml_backend_supports_op(backend, build_book(ctx.get(), g, g.layers.front(), assign))) {
            return false;
        }
        const char * env_ig_pinned = getenv("LLAMA_MOE_CACHE_IN_GRAPH_PINNED");
        const bool allow_pinned = env_ig_pinned != nullptr && atoi(env_ig_pinned) != 0;
        for (int32_t il : g.layers) {
            for (ggml_tensor * w : layers[il].experts) {
                const bool host_ok = ggml_backend_buffer_get_type(w->buffer) == buft_host || (allow_pinned && pins.has(w));
                if (!host_ok ||
                        !ggml_backend_supports_op(backend, build_fill(ctx.get(), w, bindings.at(w).cached, assign))) {
                    return false;
                }
            }
        }
        return true;
    }

    // copy the state of the cache of group g from the host to the device, if the host changed it
    void upload(group & g) {
        if (g.dev.host_newer) {
            ggml_backend_synchronize(devices[g.id].backend);

            const moe_cache_lru & lru = g.lru;

            std::vector<int32_t> map(ggml_nelements(g.dev.map), -1);
            for (int32_t il : g.layers) {
                if (lru.slot_map[il] == nullptr) {
                    continue; // a looped layer that shares the slots of its owner, the device looks it up as the owner
                }
                for (int32_t e = 0; e < lru.n_expert; ++e) {
                    const int32_t s = lru.slot_map[il][e];
                    map[lru.make_key(il, e)] = s < g.n_slots ? s : -1;
                }
            }

            // in the order of the lru tensor, its log is empty
            std::vector<int32_t> lists(ggml_nelements(g.dev.lru), 0);
            int32_t * p = lists.data();
            p = std::copy(lru.key_of.begin(),  lru.key_of.end(),  p);
            p = std::copy(lru.prev.begin(),    lru.prev.end(),    p);
            p = std::copy(lru.next.begin(),    lru.next.end(),    p);
            p = std::copy(lru.list_of.begin(), lru.list_of.end(), p);
            p = std::copy(std::begin(lru.head), std::end(lru.head), p);
            p = std::copy(std::begin(lru.tail), std::end(lru.tail), p);
            *p = lru.n_filled;

            ggml_backend_tensor_set(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
            ggml_backend_tensor_set(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
            ggml_backend_tensor_set(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
            ggml_backend_tensor_set(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
            ggml_backend_tensor_set(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));

            g.dev.host_newer = false;
        }
        g.dev.dev_newer = true;
    }

    // copy the state of the cache of group g from the device to the host, if the device changed it
    void download(group & g) {
        if (!g.dev.dev_newer) {
            return;
        }
        ggml_backend_synchronize(devices[g.id].backend);

        moe_cache_lru & lru = g.lru;

        std::vector<int32_t> map(ggml_nelements(g.dev.map));
        std::vector<int32_t> lists(ggml_nelements(g.dev.lru));
        int64_t counts[2];
        ggml_backend_tensor_get(g.dev.map,      map.data(),          0, ggml_nbytes(g.dev.map));
        ggml_backend_tensor_get(g.dev.lru,      lists.data(),        0, ggml_nbytes(g.dev.lru));
        ggml_backend_tensor_get(g.dev.crf,      lru.crf.data(),      0, ggml_nbytes(g.dev.crf));
        ggml_backend_tensor_get(g.dev.last_use, lru.last_use.data(), 0, ggml_nbytes(g.dev.last_use));
        ggml_backend_tensor_get(g.dev.clock,    lru.clock.data(),    0, lru.clock.size()*sizeof(int64_t));
        ggml_backend_tensor_get(g.dev.clock,    counts,              lru.clock.size()*sizeof(int64_t), sizeof(counts));

        for (int32_t il : g.layers) {
            if (lru.slot_map[il] == nullptr) {
                continue; // a looped layer that shares the slots of its owner
            }
            for (int32_t e = 0; e < lru.n_expert; ++e) {
                const int32_t s = map[lru.make_key(il, e)];
                lru.slot_map[il][e] = s >= 0 ? s : lru.empty;
            }
        }
        const int32_t * p = lists.data();
        for (std::vector<int32_t> * v : { &lru.key_of, &lru.prev, &lru.next }) {
            std::copy(p, p + g.n_slots, v->begin());
            p += g.n_slots;
        }
        for (int32_t i = 0; i < g.n_slots; ++i) {
            lru.list_of[i] = (int8_t) *p++;
        }
        for (int32_t * v : { lru.head, lru.tail }) {
            std::copy(p, p + moe_cache_lru::n_class, v);
            p += moe_cache_lru::n_class;
        }
        lru.n_filled = *p;

        // the lookups within the graph are of small ubatches
        size_t expert_bytes = 0;
        for (const ggml_tensor * t : g.ref) {
            expert_bytes += t->nb[2];
        }
        stats_small.hits   += counts[0] - g.dev.counts[0];
        stats_small.misses += counts[1] - g.dev.counts[1];
        stats_small.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        g.dev.counts[0] = counts[0];
        g.dev.counts[1] = counts[1];
        g.dev.dev_newer = false;
    }

    // before a graph is computed, the side that looks up the layers of a group in it gets the state of the cache
    struct input : public llm_graph_input_i {
        input(impl * cache, int32_t ig, bool in_graph) : cache(cache), ig(ig), in_graph(in_graph) {}

        void set_input(const llama_ubatch * ubatch) override {
            GGML_UNUSED(ubatch);
            if (in_graph) {
                cache->upload(cache->groups[ig]);
            } else {
                cache->download(cache->groups[ig]);
            }
        }

        bool can_reuse(const llm_graph_params & params) override {
            GGML_UNUSED(params);
            return true;
        }

        impl * cache;
        int32_t ig;
        bool in_graph;
    };

    // true if the graph g looks up the experts of the layers of group ig within the graph
    // by the size of the ubatch, which all the layers of a graph share (the last layer can have fewer tokens)
    // not with an eval callback: it can stop the graph between the lookup and the copies
    bool lookup_in_graph(const llm_graph_context & g, int32_t ig) const {
        const group & grp = groups[ig];
        const int64_t n_tokens = g.ubatch.n_tokens;
        return grp.dev.ok && g.cparams.cb_eval == nullptr && n_tokens >= 1 && n_tokens <= max_in_graph &&
            std::min<int64_t>(n_tokens*n_expert_used, grp.lru.n_expert) <= grp.n_slots;
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_resident(const ggml_tensor * t) const {
        // trainable tensors change after the copy and need their gradients: use the original
        if (t != nullptr && (t->flags & GGML_TENSOR_FLAG_PARAM)) {
            return nullptr;
        }
        const auto it = t != nullptr ? resident.find(t) : resident.end();
        return it != resident.end() ? it->second : nullptr;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend)) {
            return 0;
        }

        // the device state is newer, so the host slots are stale: the caller uploads everything
        if (g.dev_newer) {
            return 0;
        }
        // a graph that looks up this group on the device: the host does not know the cache
        if (g.dev.dev_newer) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        // while a layer is seeded, its slots are filled after its copies, so the copies read the slots it had before
        const int32_t * slots = b.il == g.sd.il ? g.sd.old_slots.data() : g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];

        if (regions != nullptr) {
            GGML_ASSERT(bank->nb[2] == dst->nb[2]);
            regions->push_back({ bank, (size_t) slots[e]*bank->nb[2], dst, (size_t) e*dst->nb[2], (size_t) n*bank->nb[2] });
            return n;
        }

        if (n*w->nb[2] < min_copy_bytes) {
            return -n;
        }

        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);
        stats_copy.calls += 1;

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il       = it->second.il;
        const bool    has_cpu  = it->second.has_cpu;
        const bool    two_pass = it->second.two_pass;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        GGML_ASSERT(!g.dev_newer);

        // no layer of the group is looked up on the device in this graph (see lookup_in_graph), and the host has the state of the cache (see input)
        GGML_ASSERT(!g.dev.dev_newer);
        g.dev.host_newer = true;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        static const bool prof_dec = std::getenv("LLAMA_DSV41_PROF_DECODE") != nullptr && std::atoi(std::getenv("LLAMA_DSV41_PROF_DECODE")) != 0;
        const bool do_prof = prof_dec && n_tokens >= 2 && n_tokens <= 16;
        const int64_t t_c0 = do_prof ? ggml_time_us() : 0;

        const size_t n_sel = (size_t) ggml_nelements(sel);
        const bool use_ids_pin = ids_pin != nullptr && ids_pin->data != nullptr && n_sel <= (size_t) ggml_nelements(ids_pin);
        int32_t * ids_dst = nullptr;
        if (use_ids_pin) {
            ids_dst = (int32_t *) ids_pin->data;
        } else {
            ids.resize(n_sel);
            ids_dst = ids.data();
        }
        ggml_backend_tensor_get_async(backend, sel, ids_dst, 0, ggml_nbytes(sel));

        static thread_local std::vector<int32_t> pf_ids;
        static thread_local std::vector<moe_cache_lru::fill> pf_fills;
        pf_ids.clear();
        int32_t pf_k = 0;
        if (l.prefetch_ids != nullptr && l.prefetch_ids->buffer != nullptr && ggml_nelements(l.prefetch_ids) > 0) {
            pf_ids.resize(ggml_nelements(l.prefetch_ids));
            pf_k = (int32_t) l.prefetch_ids->ne[0];
            ggml_backend_tensor_get_async(backend, l.prefetch_ids, pf_ids.data(), 0, ggml_nbytes(l.prefetch_ids));
        }

        // Wait for any previous layer's background CPU predictor before reading pf_held / act_pin
        cpu_pf.wait_done();
        cpu_pf.pending_kick = false;

        bool has_cpu_act = false;
        if (cpu_pf.enabled && l.prefetch_act != nullptr && l.prefetch_act->buffer != nullptr &&
                act_pin != nullptr && act_pin->data != nullptr &&
                n_tokens >= 1 && n_tokens <= 8 && (int32_t) l.prefetch_act->ne[0] == cpu_pf.n_embd &&
                ggml_nbytes(l.prefetch_act) <= ggml_nbytes(act_pin)) {
            ggml_backend_tensor_get_async(backend, l.prefetch_act, act_pin->data, 0, ggml_nbytes(l.prefetch_act));
            has_cpu_act = true;
        }

        const int64_t t_c1 = do_prof ? ggml_time_us() : 0;
        ggml_backend_synchronize(backend);
        const int64_t t_c2 = do_prof ? ggml_time_us() : 0;

        if (use_ids_pin) {
            ids.assign(ids_dst, ids_dst + n_sel);
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // If layer il-1 prefetched experts into our reserved prefetch slots, promote confirmed hits in O(1) (0 eviction on wrong guesses!)
        size_t pf_promoted = 0;
        if (cpu_pf.enabled && (cpu_pf.mode & 1) && g.lru.n_pf_reserved > 0) {
            pf_promoted = g.lru.promote_prefetched(l.owner, ids.data(), ids.size());
            cpu_pf.tot_hits += (int64_t) pf_promoted;
        }

        // part of the misses is computed on the CPU once the cache is full (or at cold_cpu_share_q while warming up)
        const uint32_t share_q = has_cpu ? (g.lru.n_filled == g.lru.main_cap() ? cpu_share_q : cold_cpu_share_q) : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        // a layer that shares the slots of its owner plans in its slot map, the owner's visit advances the clock once per ubatch
        if (!g.lru.plan(l.owner, l.owner == il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        g.gen++;
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }
        const int64_t t_c3 = do_prof ? ggml_time_us() : 0;

        // GPU-side stream wait on in-flight prefetch only when a reserved slot was promoted or legacy pf_ids path is active
        if (!cpu_pf.enabled || pf_promoted > 0 || !pf_ids.empty()) {
            next_pf.wait_on(backend);
        }
        const int64_t t_c4 = do_prof ? ggml_time_us() : 0;

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        static thread_local std::vector<void *>       h2d_dsts;
        static thread_local std::vector<const void *> h2d_srcs;
        static thread_local std::vector<size_t>       h2d_sizes;
        h2d_dsts.clear();
        h2d_srcs.clear();
        h2d_sizes.clear();
        const bool use_h2d_batch = h2d_batch_fn != nullptr && !reader;

        bool defer_all_2p = false;
        if (two_pass && dma.general && !fills.empty() && !reader &&
                fills.size() * l.experts.size() <= (size_t) down_dma::max_parts) {
            const int j2p = down_dma::boundary_two_pass(graph, g.banks[0]);
            if (j2p > 0) {
                dma.join = j2p;
                dma.wait_start = false;
                defer_all_2p = true;
            }
        }

        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            if (!two_pass && ip == 1 && src == l.slot_map && !fills.empty() &&
                    llama_inkling_dma::defer(0, *this, l, g, backend, graph, ggml_backend_tensor_set_async, bytes)) {
                static const bool announced = [] {
                    LLAMA_LOG_INFO("Inkling MoE down DMA using the shared Gemma copy queue\n");
                    return true;
                }();
                (void) announced;
                continue;
            }
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const bool use_reader    = reader && !pins.has(w);
            const bool defer_gemma = !two_pass && dma.enabled && !dma.general && src == l.slot_map && ip == 1 && l.experts.size() == 2 && !fills.empty() &&
                ids.size() <= 24 && bank->type == GGML_TYPE_Q5_1 && bank->ne[0] == 704 && bank->ne[1] == 2816 &&
                g.banks[0]->type == GGML_TYPE_Q4_K && (dma.join = down_dma::boundary(graph, g.banks[0], bank)) > 0;
            const bool defer_general = !two_pass && dma.general && (src == l.slot_map || src == l.slot_map_cpu) && ip + 1 == l.experts.size() &&
                l.experts.size() >= 2 && !fills.empty() && !use_reader && fills.size() <= (size_t) down_dma::max_parts &&
                (dma.join = down_dma::boundary(graph, g.banks[0], bank)) > 0;
            const bool defer = defer_all_2p || defer_gemma || defer_general;
            // Filter only direct writes to this bank. Scale writes and reader jobs stay on their normal path.
            const auto & send = ggml_backend_tensor_set_async;
            const auto ggml_backend_tensor_set_async = [&](ggml_backend_t b, ggml_tensor * t, const void * data,
                                                            size_t offset, size_t size) {
                if (defer && t == bank && dma.count < down_dma::max_parts) {
                    dma.bank = bank;
                    dma.parts[dma.count++] = { data, offset, size, bank };
                } else if (use_h2d_batch && b == backend && t == bank && bank->data != nullptr) {
                    h2d_dsts.push_back((char *) bank->data + offset);
                    h2d_srcs.push_back(data);
                    h2d_sizes.push_back(size);
                } else {
                    send(b, t, data, offset, size);
                }
            };
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        const void * sm_src = g.lru.slot_map[l.owner];
        size_t sm_bytes = ggml_nbytes(l.slot_map);
        if (two_pass) {
            int32_t * sm2p = (int32_t *) l.slot_map_2p->data;
            const int32_t * base_slots = g.lru.slot_map[l.owner];
            const int64_t n_exp = l.slot_map->ne[1];
            const int32_t n_sl = (int32_t) g.lru.n_slots;
            for (int64_t e = 0; e < n_exp; ++e) {
                const int32_t s = base_slots[e];
                sm2p[2*e + 0] = s < n_sl ? s : -1;
                sm2p[2*e + 1] = -1;
            }
            for (const auto & f : fills) {
                sm2p[2*f.expert + 0] = -1;
                sm2p[2*f.expert + 1] = f.slot;
            }
            sm_src   = sm2p;
            sm_bytes = ggml_nbytes(l.slot_map_2p);
        }
        if (use_h2d_batch && !h2d_dsts.empty() && dst->data != nullptr) {
            h2d_dsts.push_back(dst->data);
            h2d_srcs.push_back(sm_src);
            h2d_sizes.push_back(sm_bytes);
            h2d_batch_fn(backend, h2d_dsts.data(), h2d_srcs.data(), h2d_sizes.data(), h2d_dsts.size());
        } else {
            if (!h2d_dsts.empty()) {
                h2d_batch_fn(backend, h2d_dsts.data(), h2d_srcs.data(), h2d_sizes.data(), h2d_dsts.size());
            }
            ggml_backend_tensor_set_async(backend, dst, sm_src, 0, sm_bytes);
        }

        if (do_prof) {
            const int64_t t_c5 = ggml_time_us();
            static struct {
                int64_t calls = 0;
                double sel_get_ms = 0, sync_ms = 0, lru_ms = 0, pf_wait_ms = 0, up_sub_ms = 0, total_ms = 0;
                int64_t fills = 0, cpu = 0, hits = 0, dma_def = 0;
                size_t bytes = 0;
            } mp;
            mp.calls++;
            mp.sel_get_ms += (t_c1 - t_c0) / 1000.0;
            mp.sync_ms    += (t_c2 - t_c1) / 1000.0;
            mp.lru_ms     += (t_c3 - t_c2) / 1000.0;
            mp.pf_wait_ms += (t_c4 - t_c3) / 1000.0;
            mp.up_sub_ms  += (t_c5 - t_c4) / 1000.0;
            mp.total_ms   += (t_c5 - t_c0) / 1000.0;
            mp.fills      += (int64_t) fills.size();
            mp.cpu        += (int64_t) cpu.size();
            mp.hits       += (int64_t) n_hit;
            mp.dma_def    += (dma.count > 0 ? 1 : 0);
            mp.bytes      += bytes;
            if (mp.calls % 2000 == 0) {
                const double inv_step = 40.0 / 2000.0; // per 40-layer verify step
                LLAMA_LOG_INFO("[PROF_DEC moe_copy] calls=%lld (per 40-layer step) | total=%.2f ms (sel_get=%.2f sync_wait=%.2f lru=%.2f pf_wait=%.2f up_submit=%.2f) | fills=%.1f cpu=%.1f hits=%.1f dma_def=%.1f up=%.0f MiB\n",
                    (long long) mp.calls,
                    mp.total_ms*inv_step, mp.sel_get_ms*inv_step, mp.sync_ms*inv_step, mp.lru_ms*inv_step, mp.pf_wait_ms*inv_step, mp.up_sub_ms*inv_step,
                    mp.fills*inv_step, mp.cpu*inv_step, mp.hits*inv_step, mp.dma_def*inv_step, (mp.bytes/(1024.0*1024.0))*inv_step);
                mp.sel_get_ms = mp.sync_ms = mp.lru_ms = mp.pf_wait_ms = mp.up_sub_ms = mp.total_ms = 0;
                mp.fills = mp.cpu = mp.hits = mp.dma_def = 0;
                mp.bytes = 0;
            }
        }

        // Plan async next-layer prefetch for il + 1 with per-layer slack-aware budgeting
        if (has_cpu_act && il + 1 < (int32_t) layers.size()) {
            const int32_t pf_budget = cpu_pf.compute_budget((int32_t) fills.size(), (int32_t) cpu.size());
            if (pf_budget > 0) {
                if (pf_budget == 1) cpu_pf.tot_b1++; else cpu_pf.tot_b2++;
                // Copy pinned activation to worker's private buffer (~10 us) and schedule kick AFTER dma.submit()
                memcpy(cpu_pf.act_copy.data(), act_pin->data, (size_t) n_tokens * cpu_pf.n_embd * sizeof(float));
                cpu_pf.next_job = { il, (int32_t) n_tokens, pf_budget, (int32_t) fills.size(), backend, false };
                cpu_pf.pending_kick = true;
            } else {
                cpu_pf.tot_skips++;
            }
            cpu_pf.log_progress_if_due();
        }

        if (!pf_ids.empty() && il + 1 < (int32_t) layers.size()) {
            const layer & nl = layers[il + 1];
            if (nl.ig == l.ig && nl.owner >= 0 && nl.owner != l.owner && nl.experts.size() == l.experts.size()) {
                static const size_t max_pf = [] {
                    const char * e = std::getenv("LLAMA_DSV41_PREFETCH_MAX");
                    return (e && std::atoi(e) > 0) ? (size_t) std::atoi(e) : (size_t) 4;
                }();
                static const int32_t min_votes = [] {
                    const char * e = std::getenv("LLAMA_DSV41_PREFETCH_MIN_VOTES");
                    return (e && std::atoi(e) > 0) ? std::atoi(e) : 2;
                }();
                bool all_pinned = true;
                for (size_t ip = 0; ip < nl.experts.size(); ++ip) {
                    if (reader && !pins.has(nl.experts[ip])) {
                        all_pinned = false;
                        break;
                    }
                }
                if (all_pinned) {
                    g.lru.plan_prefetch(nl.owner, l.owner, pf_ids.data(), pf_ids.size(), pf_k, max_pf, min_votes, pf_fills);
                    if (!pf_fills.empty()) {
                        size_t pf_bytes = 0;
                        for (size_t ip = 0; ip < nl.experts.size(); ++ip) {
                            const ggml_tensor * w = nl.experts[ip];
                            ggml_tensor * bank = g.banks[ip];
                            const size_t expert_size = w->nb[2];
                            for (size_t i = 0; i < pf_fills.size(); ) {
                                size_t n = 1;
                                while (i + n < pf_fills.size() &&
                                       pf_fills[i + n].expert == pf_fills[i].expert + (int32_t) n &&
                                       pf_fills[i + n].slot   == pf_fills[i].slot   + (int32_t) n) {
                                    n++;
                                }
                                const uint8_t * psrc = (const uint8_t *) w->data + pf_fills[i].expert * expert_size;
                                if (next_pf.count < next_layer_prefetch::max_parts) {
                                    next_pf.parts[next_pf.count++] = { bank, psrc, pf_fills[i].slot * expert_size, n * expert_size };
                                    pf_bytes += n * expert_size;
                                }
                                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                        const int64_t rows = g.scale_rows[ip][k];
                                        const size_t scale_size = rows * sizeof(float);
                                        if (next_pf.count < next_layer_prefetch::max_parts) {
                                            next_pf.parts[next_pf.count++] = { scale_bank, nl.scales[ip][k].data() + pf_fills[i].expert * rows, pf_fills[i].slot * scale_size, n * scale_size };
                                            pf_bytes += n * scale_size;
                                        }
                                    }
                                }
                                i += n;
                            }
                        }
                        next_pf.total_experts += pf_fills.size();
                        next_pf.total_bytes   += pf_bytes;
                        st.bytes              += pf_bytes;
                    }
                }
            }
        }

        return true;
    }

    void vram_lend() {
        if (no_alloc || vram_lent) {
            return;
        }
        cpu_pf.wait_done();
        next_pf.sync_host(dma);
        for (auto & l : layers) {
            l.prefetch_ids = nullptr;
            l.prefetch_act = nullptr;
        }
        size_t freed = 0;
        for (device & d : devices) {
            if (d.buf) {
                freed += ggml_backend_buffer_get_size(d.buf.get());
                d.buf.reset();
            }
            if (d.ctx) {
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    t->buffer = nullptr;
                    t->data   = nullptr;
                }
            }
        }
        for (group & g : groups) {
            if (g.dev.buf) {
                freed += ggml_backend_buffer_get_size(g.dev.buf.get());
                g.dev.buf.reset();
            }
            if (g.dev.ctx) {
                for (ggml_tensor * t = ggml_get_first_tensor(g.dev.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.dev.ctx.get(), t)) {
                    t->buffer = nullptr;
                    t->data   = nullptr;
                }
            }
        }
        pf_tally.reset(layers.size());
        vram_lent = true;
        LLAMA_LOG_INFO("%s: lent %.2f MiB of MoE cache VRAM for prefill (host pins preserved)\n", __func__, freed/1024.0/1024.0);
    }

    void record_prefill_routes(const std::vector<std::pair<int32_t, ggml_tensor *>> & route_ids) {
        if (!prefill_prep_enabled || route_ids.empty()) {
            return;
        }
        if (pf_tally.score.size() != layers.size()) {
            pf_tally.reset(layers.size());
        }
        static thread_local std::vector<int32_t> ids_buf;
        static thread_local std::vector<float>   tok_w;
        int64_t ubatch_tokens = 0;

        for (const auto & [il, t] : route_ids) {
            if (t == nullptr || t->buffer == nullptr || il < 0 || il >= (int32_t) layers.size()) {
                continue;
            }
            const layer & l = layers[il];
            if (l.ig < 0 || l.owner < 0) {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_I32 && ggml_is_contiguous(t));
            const int32_t owner    = l.owner;
            const group & g        = groups[l.ig];
            const int32_t n_expert = g.lru.n_expert;
            const int32_t n_used   = (int32_t) t->ne[0];
            const int64_t n_tok    = t->ne[1];
            if (n_used <= 0 || n_tok <= 0) {
                continue;
            }
            if (ubatch_tokens == 0) {
                ubatch_tokens = n_tok;
                if (prefill_decay_hl > 0.0f) {
                    tok_w.resize((size_t) n_tok);
                    const float inv_hl = 1.0f / prefill_decay_hl;
                    for (int64_t it = 0; it < n_tok; ++it) {
                        tok_w[(size_t) it] = std::exp2(-(float) (n_tok - 1 - it) * inv_hl);
                    }
                }
            }
            ids_buf.resize((size_t) n_used * (size_t) n_tok);
            ggml_backend_tensor_get(t, ids_buf.data(), 0, ggml_nbytes(t));

            auto & sc = pf_tally.score[owner];
            if ((int32_t) sc.size() != n_expert) {
                sc.assign(n_expert, 0.0f);
            }
            if (prefill_decay_hl > 0.0f) {
                const float ubatch_decay = std::exp2(-(float) n_tok / prefill_decay_hl);
                for (float & v : sc) {
                    v *= ubatch_decay;
                }
                pf_tally.tok_weight[owner] *= (double) ubatch_decay;
                double sum_w = 0.0;
                const bool same_len = (int64_t) tok_w.size() == n_tok;
                const float inv_hl = 1.0f / prefill_decay_hl;
                for (int64_t it = 0; it < n_tok; ++it) {
                    const float w = same_len ? tok_w[(size_t) it] : std::exp2(-(float) (n_tok - 1 - it) * inv_hl);
                    sum_w += (double) w;
                    const int32_t * row = ids_buf.data() + it * n_used;
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = row[k];
                        if (e >= 0 && e < n_expert) {
                            sc[e] += w;
                        }
                    }
                }
                pf_tally.tok_weight[owner] += sum_w;
            } else {
                for (int64_t i = 0; i < n_tok * n_used; ++i) {
                    const int32_t e = ids_buf[(size_t) i];
                    if (e >= 0 && e < n_expert) {
                        sc[e] += 1.0f;
                    }
                }
                pf_tally.tok_weight[owner] += (double) n_tok;
            }
        }
        if (ubatch_tokens > 0) {
            pf_tally.n_tokens += ubatch_tokens;
            pf_tally.n_ubatches++;
        }
    }

    void prefill_prepare() {
        if (!prefill_prep_enabled || pf_tally.n_tokens <= 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        struct item {
            int32_t il;
            int32_t e;
            float   prob;
            int32_t slot;
        };
        std::vector<item> cands;
        std::vector<item> chosen;
        std::vector<item> layer_cands;
        std::vector<int32_t> order;
        std::vector<void *>       h2d_dsts;
        std::vector<const void *> h2d_srcs;
        std::vector<size_t>       h2d_sizes;

        int64_t tot_filled = 0;
        int64_t tot_cap    = 0;
        size_t  tot_bytes  = 0;

        for (group & g : groups) {
            moe_cache_lru & lru = g.lru;
            const int32_t cap = lru.main_cap();
            if (cap <= 0 || g.n_owners <= 0) {
                continue;
            }
            tot_cap += cap;
            const int32_t n_expert = lru.n_expert;

            cands.clear();
            for (int32_t il : g.layers) {
                if (layers[il].owner != il || layers[il].experts.empty()) {
                    continue;
                }
                const bool has_sc = (size_t) il < pf_tally.score.size() &&
                                    pf_tally.score[il].size() == (size_t) n_expert &&
                                    (size_t) il < pf_tally.tok_weight.size() &&
                                    pf_tally.tok_weight[il] > 0.0;
                if (!has_sc) {
                    continue;
                }
                const auto & sc = pf_tally.score[il];
                const float inv_tw = (float) (1.0 / pf_tally.tok_weight[il]);
                for (int32_t e = 0; e < n_expert; ++e) {
                    const float p = sc[e] * inv_tw;
                    const int32_t key = lru.make_key(il, e);
                    if (p > 0.0f) {
                        if (prefill_crf_scale > 0.0f) {
                            lru.crf[key]      = prefill_crf_scale * p;
                            lru.last_use[key] = lru.clock[il];
                        } else {
                            lru.crf[key]      = 0.0f;
                            lru.last_use[key] = -1;
                        }
                        cands.push_back({ il, e, p, -1 });
                    } else {
                        lru.crf[key]      = 0.0f;
                        lru.last_use[key] = -1;
                    }
                }
            }

            const int32_t target_fill = std::clamp((int32_t) std::lround((double) cap * (double) prefill_fill_frac), 0, cap);
            if (target_fill <= 0 || cands.empty()) {
                continue;
            }

            chosen.clear();
            if (prefill_global_rank) {
                const size_t n_take = std::min<size_t>((size_t) target_fill, cands.size());
                if (n_take < cands.size()) {
                    std::nth_element(cands.begin(), cands.begin() + n_take, cands.end(), [](const item & a, const item & b) {
                        return a.prob != b.prob ? a.prob > b.prob : (a.il != b.il ? a.il < b.il : a.e < b.e);
                    });
                    cands.resize(n_take);
                }
                chosen = cands;
            } else {
                const int32_t base_q = target_fill / g.n_owners;
                int32_t rem = target_fill % g.n_owners;
                for (int32_t il : g.layers) {
                    if (layers[il].owner != il || layers[il].experts.empty()) {
                        continue;
                    }
                    const int32_t q = base_q + (rem > 0 ? 1 : 0);
                    if (rem > 0) {
                        rem--;
                    }
                    if (q <= 0 || (size_t) il >= pf_tally.score.size() || pf_tally.score[il].size() != (size_t) n_expert || pf_tally.tok_weight[il] <= 0.0) {
                        continue;
                    }
                    const auto & sc = pf_tally.score[il];
                    const float inv_tw = (float) (1.0 / pf_tally.tok_weight[il]);
                    layer_cands.clear();
                    for (int32_t e = 0; e < n_expert; ++e) {
                        if (sc[e] > 0.0f) {
                            layer_cands.push_back({ il, e, sc[e] * inv_tw, -1 });
                        }
                    }
                    const size_t n_take = std::min<size_t>((size_t) q, layer_cands.size());
                    if (n_take < layer_cands.size()) {
                        std::nth_element(layer_cands.begin(), layer_cands.begin() + n_take, layer_cands.end(), [](const item & a, const item & b) {
                            return a.prob != b.prob ? a.prob > b.prob : a.e < b.e;
                        });
                        layer_cands.resize(n_take);
                    }
                    chosen.insert(chosen.end(), layer_cands.begin(), layer_cands.end());
                }
            }

            if (chosen.empty()) {
                continue;
            }

            // Sort chosen by (il, e) for physical slot assignment so consecutive experts coalesce in H2D DMA
            std::sort(chosen.begin(), chosen.end(), [](const item & a, const item & b) {
                return a.il != b.il ? a.il < b.il : a.e < b.e;
            });
            const int32_t n_fill = (int32_t) chosen.size();
            for (int32_t s = 0; s < n_fill; ++s) {
                chosen[(size_t) s].slot = s;
                const int32_t il  = chosen[(size_t) s].il;
                const int32_t e   = chosen[(size_t) s].e;
                const int32_t key = lru.make_key(il, e);
                lru.key_of[s] = key;
                lru.slot_map[il][e] = s;
                if (lru.last_use[key] < 0) {
                    lru.last_use[key] = lru.clock[il];
                }
            }
            lru.n_filled = n_fill;

            // Attach filled slots to class LRU tails in ascending prob order; empty slots [n_fill..cap-1] stay at head[0]
            order.resize((size_t) n_fill);
            for (int32_t i = 0; i < n_fill; ++i) {
                order[(size_t) i] = i;
            }
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                const auto & ia = chosen[(size_t) a];
                const auto & ib = chosen[(size_t) b];
                return ia.prob != ib.prob ? ia.prob < ib.prob : (ia.il != ib.il ? ia.il < ib.il : ia.e < ib.e);
            });
            for (int32_t idx : order) {
                const auto & it = chosen[(size_t) idx];
                const int32_t key = lru.make_key(it.il, it.e);
                const int cls = std::clamp(moe_cache_lru::class_of_crf(std::max(1.0f, lru.crf[key])), 0, moe_cache_lru::n_class - 1);
                lru.move(it.slot, cls);
            }

            ggml_backend_t backend = devices[g.id].backend;
            const bool can_batch = h2d_batch_fn != nullptr;
            auto flush_h2d = [&]() {
                if (h2d_dsts.empty()) {
                    return;
                }
                h2d_batch_fn(backend, h2d_dsts.data(), h2d_srcs.data(), h2d_sizes.data(), h2d_dsts.size());
                h2d_dsts.clear();
                h2d_srcs.clear();
                h2d_sizes.clear();
            };

            size_t group_bytes = 0;
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                ggml_tensor * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (int32_t i = 0; i < n_fill; ) {
                    const int32_t il = chosen[(size_t) i].il;
                    const layer & l = layers[il];
                    const ggml_tensor * w = l.experts[ip];
                    GGML_ASSERT(w->nb[2] == expert_size);
                    int32_t n = 1;
                    while (i + n < n_fill &&
                           chosen[(size_t) (i + n)].il == il &&
                           chosen[(size_t) (i + n)].e == chosen[(size_t) i].e + n &&
                           chosen[(size_t) (i + n)].slot == chosen[(size_t) i].slot + n) {
                        n++;
                    }
                    const uint8_t * src_ptr = (const uint8_t *) w->data + (size_t) chosen[(size_t) i].e * expert_size;
                    const size_t dst_off    = (size_t) chosen[(size_t) i].slot * expert_size;
                    const size_t run_bytes  = (size_t) n * expert_size;
                    const bool use_reader   = reader && !pins.has(w);
                    if (use_reader) {
                        uploads.push_back({ bank, dst_off, src_ptr, run_bytes });
                    } else if (can_batch && bank->data != nullptr) {
                        h2d_dsts.push_back((char *) bank->data + dst_off);
                        h2d_srcs.push_back(src_ptr);
                        h2d_sizes.push_back(run_bytes);
                        if (h2d_dsts.size() >= 128) {
                            flush_h2d();
                        }
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src_ptr, dst_off, run_bytes);
                    }
                    group_bytes += run_bytes;

                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows * sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank,
                                l.scales[ip][k].data() + (size_t) chosen[(size_t) i].e * rows,
                                (size_t) chosen[(size_t) i].slot * scale_size, (size_t) n * scale_size);
                            group_bytes += (size_t) n * scale_size;
                        }
                    }
                    i += n;
                }
            }
            flush_h2d();
            if (!uploads.empty()) {
                reader->upload(backend, uploads);
                uploads.clear();
            }
            tot_filled += n_fill;
            tot_bytes  += group_bytes;
            stats_seed.misses += (size_t) n_fill;
            stats_seed.bytes  += group_bytes;
        }

        for (device & d : devices) {
            if (d.backend != nullptr) {
                ggml_backend_synchronize(d.backend);
            }
        }
        const int64_t n_tok_rec = pf_tally.n_tokens;
        const int64_t n_ub_rec  = pf_tally.n_ubatches;
        pf_tally.reset(layers.size());
        const double ms   = (ggml_time_us() - t0) / 1000.0;
        const double gbps = ms > 0.0 ? (tot_bytes / 1e9) / (ms / 1000.0) : 0.0;
        LLAMA_LOG_INFO("%s: prefill-prepared %lld/%lld slots (%.1f%%) from %lld prompt tok (%lld ub): %.2f MiB in %.1f ms (%.1f GB/s; decay=%.0f crf=%.1f global=%d cold_cs=%.2f)\n",
            __func__, (long long) tot_filled, (long long) tot_cap,
            tot_cap > 0 ? 100.0 * (double) tot_filled / (double) tot_cap : 0.0,
            (long long) n_tok_rec, (long long) n_ub_rec,
            tot_bytes / (1024.0 * 1024.0), ms, gbps,
            prefill_decay_hl, prefill_crf_scale, (int) prefill_global_rank, cold_cpu_share_f);
    }

    void vram_reclaim() {
        if (no_alloc || !vram_lent) {
            return;
        }
        size_t reclaimed = 0;
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, false, "MoE cache");
            ggml_backend_buffer_clear(d.buf.get(), 0);
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            reclaimed += d.buf_size;
        }
        if (buf_host) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff);
        }
        for (group & g : groups) {
            for (const auto & banks : g.scale_banks) {
                if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                    const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                    ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                }
            }
        }
        for (const auto & [dst, src] : scalar_scales) {
            float v;
            ggml_backend_tensor_get(src, &v, 0, sizeof(v));
            ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
        }
        for (const auto & [t, copy] : resident) {
            ggml_backend_tensor_set(copy, t->data, 0, ggml_nbytes(t));
        }
        for (group & g : groups) {
            g.lru.reset_slots();
            for (int32_t il : g.layers) {
                layers[il].cpu_experts.clear();
                layers[il].cpu_acc = 0;
                if (layers[il].slot_map != nullptr) {
                    int32_t * slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    if (layers[il].owner == il) {
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
            if (g.dev.ok && g.dev.ctx) {
                device & d = devices[g.id];
                g.dev.buf = llama_memory_bufs::alloc_buf(g.dev.ctx.get(), d.buft, false, "MoE cache state");
                ggml_backend_buffer_clear(g.dev.buf.get(), 0);
                const std::vector<float> tables = moe_cache_lru::device_tables();
                ggml_backend_tensor_set(g.dev.decay, tables.data(), 0, ggml_nbytes(g.dev.decay));
                ggml_backend_buffer_set_usage(g.dev.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                g.dev.host_newer = true;
                g.dev.dev_newer  = false;
                g.dev.counts[0]  = 0;
                g.dev.counts[1]  = 0;
                reclaimed += ggml_backend_buffer_get_size(g.dev.buf.get());
            }
            g.dev_newer = false;
            g.gen++;
        }
        prefill_prepare();
        for (group & g : groups) {
            if (g.dev_lookup && g.map != nullptr && g.state != nullptr) {
                upload_lookup(g);
            }
        }
        vram_lent = false;
        LLAMA_LOG_INFO("%s: reclaimed %.2f MiB of MoE cache VRAM for decode\n", __func__, reclaimed/1024.0/1024.0);
    }

    void count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions) {
        if (bindings.find(w) == bindings.end()) {
            return;
        }
        n_batches++;
        for (const auto & r : regions) {
            stats & st = r.src == w ? stats_upload : stats_copy;
            if (r.src == w) {
                st.misses += r.size/w->nb[2];
            } else {
                st.hits   += r.size/w->nb[2];
            }
            st.bytes += r.size;
            st.calls += 1;
        }
    }

    void count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes) {
        if (bindings.find(w) != bindings.end()) {
            stats_upload.misses += n_experts;
            stats_upload.bytes  += bytes;
            stats_upload.calls  += 1;
        }
    }

    bool seeds(const llama_moe_cache_layer & layer, int64_t n_ubatch) const {
        const bool enabled = vram_lent ? prefill_prep_enabled : seed_enabled;
        const int64_t min_ubatch = vram_lent ? 8 : max_batch;
        if (!enabled || n_ubatch <= min_ubatch || layer.il < 0 || layer.il >= (int32_t) layers.size() || layers[layer.il].ig < 0) {
            return false;
        }
        for (const ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w != nullptr && get_experts(w) == nullptr) {
                return false;
            }
        }
        return true;
    }

    static bool seed_plan(moe_cache_lru & lru, int32_t il, const std::vector<int32_t> & ids, std::vector<moe_cache_lru::fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;
        if (++lru.seen_gen == 0) {
            std::fill(lru.seen.begin(), lru.seen.end(), 0);
            lru.seen_gen = 1;
        }
        lru.uniq.clear();
        for (const int32_t e : ids) {
            GGML_ASSERT(e >= 0 && e < lru.n_expert);
            if (lru.seen[e] != lru.seen_gen) {
                lru.seen[e] = lru.seen_gen;
                lru.uniq.push_back(e);
            }
        }
        if (lru.uniq.size() > (size_t) lru.n_slots) {
            return false;
        }
        int32_t * slots = lru.slot_map[il];
        lru.misses.clear();
        for (const int32_t e : lru.uniq) {
            const int32_t key = lru.make_key(il, e);
            lru.use(il, key);
            if (slots[e] < lru.n_slots) {
                lru.move(slots[e], lru.class_of(key));
                n_hit++;
            } else {
                lru.misses.push_back(e);
            }
        }
        std::sort(lru.misses.begin(), lru.misses.end());
        for (const int32_t e : lru.misses) {
            const int32_t s = lru.victim(il);
            if (lru.key_of[s] >= 0) {
                lru.slot_map[lru.key_layer(lru.key_of[s])][lru.key_expert(lru.key_of[s])] = lru.empty;
            } else {
                lru.n_filled++;
            }
            const int32_t key = lru.make_key(il, e);
            lru.key_of[s] = key;
            slots[e]      = s;
            lru.move(s, lru.class_of(key));
            fills.push_back({ e, s });
        }
        return true;
    }

    void seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const binding & b = it->second;
        const layer & l = layers[b.il];
        group & g = groups[l.ig];
        if (ggml_backend_get_device(backend) != ggml_backend_get_device(devices[g.id].backend) || g.dev_newer || g.dev.dev_newer) {
            return;
        }

        seed_state & sd = g.sd;
        if (b.il != sd.il) {
            seed_end(g);

            moe_cache_lru & lru = g.lru;
            const int32_t n_expert = lru.n_expert;
            size_t n_seed = g.n_slots / g.layers.size();
            if (n_seed == 0) {
                const size_t pos = std::find(g.layers.begin(), g.layers.end(), b.il) - g.layers.begin();
                n_seed = pos < (size_t) g.n_slots ? 1 : 0;
            }
            GGML_ASSERT((int32_t) counts.size() == n_expert && (int32_t) staged.size() == n_expert);
            seed_ids.clear();
            for (int32_t e = 0; e < n_expert; ++e) {
                if (counts[e] > 0 && staged[e]) {
                    seed_ids.push_back(e);
                }
            }
            if (n_seed < seed_ids.size()) {
                std::partial_sort(seed_ids.begin(), seed_ids.begin() + n_seed, seed_ids.end(), [&](int32_t a, int32_t c) {
                    return counts[a] != counts[c] ? counts[a] > counts[c] : a < c;
                });
                seed_ids.resize(n_seed);
            }
            if (seed_ids.empty()) {
                return;
            }

            const int32_t * slots = lru.slot_map[b.il];
            sd.il = b.il;
            sd.old_slots.assign(slots, slots + n_expert);
            sd.done = 0;
            sd.old_key_of  = lru.key_of;
            sd.old_prev    = lru.prev;
            sd.old_next    = lru.next;
            sd.old_list_of = lru.list_of;
            std::copy(lru.head, lru.head + moe_cache_lru::n_class, sd.old_head.begin());
            std::copy(lru.tail, lru.tail + moe_cache_lru::n_class, sd.old_tail.begin());
            sd.old_use.clear();
            for (int32_t e : seed_ids) {
                const int32_t key = lru.make_key(b.il, e);
                sd.old_use.push_back({ key, lru.crf[key], lru.last_use[key] });
            }

            size_t n_hit = 0;
            const bool ok = seed_plan(lru, b.il, seed_ids, sd.fills, n_hit);
            GGML_ASSERT(ok);
            g.gen++;
            g.dev.host_newer = true; // the lookup within the graph reads the seeded state
            sd.gen = g.gen;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_tensor * src  = const_cast<ggml_tensor *>(dst);
        const auto & fills = sd.fills;

        // an expert tensor whose copy lacks a planned expert (e.g. only routed experts uploaded) must not fill the slots, seed_end then drops the layer
        GGML_ASSERT(staged.size() == (size_t) w->ne[2]);
        for (const auto & f : fills) {
            if (!staged[f.expert]) {
                seed_unstaged++;
                return;
            }
        }
        if (seed_check) {
            for (const auto & f : fills) {
                sd.pending.push_back({ w, bank, f.expert, f.slot });
            }
        }

        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
            ggml_tensor * scale_bank = g.scale_banks[b.ip][k];
            if (scale_bank == nullptr) {
                continue;
            }
            const int64_t rows = g.scale_rows[b.ip][k];
            const size_t scale_size = rows*sizeof(float);
            for (const auto & f : fills) {
                ggml_backend_tensor_set_async(backend, scale_bank, l.scales[b.ip][k].data() + f.expert*rows, f.slot*scale_size, scale_size);
                stats_seed.bytes += scale_size;
            }
        }

        seed_regions.clear();
        for (size_t i = 0; i < fills.size();) {
            size_t n = 1;
            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                n++;
            }
            seed_regions.push_back({ src, (size_t) fills[i].expert*src->nb[2], bank, (size_t) fills[i].slot*bank->nb[2], n*src->nb[2] });
            i += n;
        }
        if (!seed_regions.empty() && ggml_backend_tensor_copy_regions_async(backend, seed_regions.data(), seed_regions.size())) {
            for (const auto & r : seed_regions) {
                stats_seed.bytes += r.size;
            }
            sd.done |= 1u << b.ip;
            return;
        }

        for (size_t i = 0; i < fills.size();) {
            size_t n = 1;
            while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                n++;
            }
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), src,  src->ne[0],  src->ne[1],  n, src->nb[1],  src->nb[2],  fills[i].expert*src->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], fills[i].slot*bank->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
            stats_seed.bytes += ggml_nbytes(src_view);
            i += n;
        }
        sd.done |= 1u << b.ip;
    }

    void seed_end(group & g) {
        seed_state & sd = g.sd;
        if (sd.il < 0) {
            return;
        }
        const layer & l = layers[sd.il];
        moe_cache_lru & lru = g.lru;
        if (sd.done == (1u << l.experts.size()) - 1) {
            stats_seed.misses += sd.fills.size();
            seed_committed.insert(seed_committed.end(), sd.pending.begin(), sd.pending.end());
        } else {
            // a host lookup of another layer may have reassigned a slot since the plan, its new owner stays
            for (const auto & f : sd.fills) {
                if (lru.slot_map[sd.il][f.expert] == f.slot) {
                    lru.slot_map[sd.il][f.expert] = lru.empty;
                }
                if (lru.key_of[f.slot] == lru.make_key(sd.il, f.expert)) {
                    lru.key_of[f.slot] = -1;
                }
            }
            if (g.gen == sd.gen) {
                if (sd.done == 0) {
                    for (const auto & f : sd.fills) {
                        const int32_t k = sd.old_key_of[f.slot];
                        lru.key_of[f.slot] = k;
                        if (k >= 0) {
                            lru.slot_map[lru.key_layer(k)][lru.key_expert(k)] = f.slot;
                        }
                    }
                }
                lru.prev    = sd.old_prev;
                lru.next    = sd.old_next;
                lru.list_of = sd.old_list_of;
                std::copy(sd.old_head.begin(), sd.old_head.end(), lru.head);
                std::copy(sd.old_tail.begin(), sd.old_tail.end(), lru.tail);
                for (const auto & u : sd.old_use) {
                    lru.crf[u.key]      = u.crf;
                    lru.last_use[u.key] = u.last_use;
                }
            }
            lru.n_filled = (int32_t) std::count_if(lru.key_of.begin(), lru.key_of.end(), [](int32_t k) { return k >= 0; });
            g.gen++;
            g.dev.host_newer = true;
        }
        sd.il = -1;
        sd.fills.clear();
        sd.pending.clear();
        sd.old_use.clear();
    }

    void seed_end() {
        for (group & g : groups) {
            seed_end(g);
        }
    }

    // fill the empty cache once at load, so the first prompt finds as many experts in device memory as a layer split would keep
    // (without it the first prompt uploads nearly every expert): every cached layer gets an equal share of the slots, its lowest
    // expert ids (no routing is known yet, a later prompt seeds the experts it uses)
    // off unless LLAMA_MOE_CACHE_WARM is set to a non-zero value: --fit sets it when it picks the cache over a layer split that
    // a prompt-only launch would keep (the case where the empty cache costs the first prompt against the split); after a full
    // fill later 8K prompts on an RTX 4090 ran 2% slower (MTP), so it is not worth it where the split was never the choice
    // only for a group whose slots hold at least LLAMA_MOE_CACHE_WARM_MIN (default 0.75) of its experts: an unrouted fill hits about
    // that share, below it the first prompt still uploads most experts (RTX 5060 Ti, 58-65%: no gain, and 1-2% slower later prompts)
    void warm() {
        if (no_alloc) {
            return;
        }
        // read at each call: --fit decides after its memory measurements, which create (no_alloc) contexts first
        const char * env_warm = getenv("LLAMA_MOE_CACHE_WARM");
        if (env_warm == nullptr || atoi(env_warm) == 0) {
            return;
        }
        const char * env_min = getenv("LLAMA_MOE_CACHE_WARM_MIN");
        const double min_share = env_min != nullptr ? atof(env_min) : 0.75;
        const int64_t t0 = ggml_time_us();
        const size_t bytes0 = stats_seed.bytes;
        int32_t n_layers = 0;
        for (group & g : groups) {
            if (g.n_slots == 0 || g.lru.n_filled > 0 || g.dev_newer || g.n_owners == 0) {
                continue;
            }
            const double share = (double) g.n_slots/((double) g.n_owners*g.ref[0]->ne[2]);
            if (share < min_share) {
                LLAMA_LOG_INFO("%s: the MoE cache holds %.0f%% of the experts of %d layers, below %.0f%%: not filled at load\n",
                    __func__, 100.0*share, g.n_owners, 100.0*min_share);
                continue;
            }
            ggml_backend_t backend = devices[g.id].backend;
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.owner != il || l.experts.empty()) {
                    continue;
                }
                const int64_t n_expert = l.experts[0]->ne[2];
                const std::vector<int32_t> counts(n_expert, 1);
                const std::vector<bool>    staged(n_expert, true);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    GGML_ASSERT(g.banks[ip]->nb[2] == l.experts[ip]->nb[2]);
                    seed(backend, l.experts[ip], l.experts[ip], counts, staged);
                }
                n_layers++;
            }
            seed_end(g);
            ggml_backend_synchronize(backend);
        }
        if (n_layers > 0) {
            LLAMA_LOG_INFO("%s: filled the MoE cache for %d layers with %.2f MiB of experts in %.2f s (LLAMA_MOE_CACHE_WARM=0 disables)\n",
                __func__, n_layers, (stats_seed.bytes - bytes0)/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
        }
    }

    // call only after the seeding ubatch has completed on the devices
    void seed_verify() {
        if (seed_committed.empty()) {
            return;
        }
        std::vector<uint8_t> buf;
        size_t n_bad     = 0;
        size_t n_checked = 0;
        for (const auto & r : seed_committed) {
            const binding & b = bindings.at(r.w);
            const group   & g = groups[layers[b.il].ig];
            if (g.dev_newer || g.dev.dev_newer || g.lru.key_of[r.slot] != g.lru.make_key(b.il, r.expert)) {
                continue;
            }
            n_checked++;
            const size_t size = r.w->nb[2];
            GGML_ASSERT(r.bank->nb[2] == size && r.w->data != nullptr);
            buf.resize(size);
            ggml_backend_tensor_get(r.bank, buf.data(), (size_t) r.slot*r.bank->nb[2], size);
            if (memcmp(buf.data(), (const uint8_t *) r.w->data + (size_t) r.expert*size, size) != 0) {
                n_bad++;
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: seed check: %zu expert copies verified, %zu mismatches, %zu evicted since\n",
            n_checked, n_bad, seed_committed.size() - n_checked);
        seed_checked    += n_checked;
        seed_mismatches += n_bad;
        seed_committed.clear();
    }

    void set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        seed_counts.resize(layers.size());
        seed_counts[it->second.il] = counts;
    }

    const std::vector<int32_t> * get_seed_counts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        if (it == bindings.end() || (size_t) it->second.il >= seed_counts.size()) {
            return nullptr;
        }
        const auto & c = seed_counts[it->second.il];
        return (int64_t) c.size() == w->ne[2] ? &c : nullptr;
    }

    void clear_seed_counts() {
        seed_counts.clear();
    }

    bool has_seed_counts() const {
        return std::any_of(seed_counts.begin(), seed_counts.end(), [](const std::vector<int32_t> & c) { return !c.empty(); });
    }

    mutable stats device_last; // last device read, served while a graph is being computed

    // the lookups done on the device count in each group's state tensor
    // sync: wait for the device first; not from the destructor, where the backends are already freed
    stats device_stats(bool sync) const {
        stats st;
        // the lookups within the graph since the last download, which adds them to stats_small (see download)
        for (const group & g : groups) {
            if (no_alloc || !g.dev.ok || !g.dev.dev_newer) {
                continue;
            }
            if (sync) {
                ggml_backend_synchronize(devices[g.id].backend);
            }
            int64_t counts[2] = { 0, 0 };
            ggml_backend_tensor_get(g.dev.clock, counts, g.lru.clock.size()*sizeof(int64_t), sizeof(counts));
            size_t expert_bytes = 0;
            for (const ggml_tensor * t : g.ref) {
                expert_bytes += t->nb[2];
            }
            st.hits   += counts[0] - g.dev.counts[0];
            st.misses += counts[1] - g.dev.counts[1];
            st.bytes  += (counts[1] - g.dev.counts[1])*expert_bytes;
        }
        if (!device_lookup || no_alloc) {
            return st;
        }
        for (const group & g : groups) {
            if (!g.dev_lookup || g.n_slots == 0 || g.state == nullptr) {
                continue;
            }
            // the getter of some backends (CUDA) does not wait for the compute stream
            if (sync) {
                ggml_backend_synchronize(devices[g.id].backend);
            }
            uint64_t cnt[2] = { 0, 0 };
            ggml_backend_tensor_get(g.state, cnt, 2*sizeof(int32_t), sizeof(cnt));
            st.hits   += cnt[0];
            st.misses += cnt[1];
            st.bytes  += cnt[1]*g.expert_bytes;
        }
        device_last = st;
        return st;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (device_lookup && !no_alloc) {
            const stats st = device_stats(false);
            log("device lookups (ubatch <= 32)", st);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_upload.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts uploaded, %.2f MiB\n", stats_upload.misses, stats_upload.bytes/1024.0/1024.0);
        }
        if (n_large_ubatches > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu ubatches, copies per ubatch: %.1f from the cache, %.1f uploads, in %.1f batched calls\n",
                n_large_ubatches, (double) stats_copy.calls/n_large_ubatches, (double) stats_upload.calls/n_large_ubatches, (double) n_batches/n_large_ubatches);
        }
        if (stats_seed.misses > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts admitted to the cache, %.2f MiB\n", stats_seed.misses, stats_seed.bytes/1024.0/1024.0);
        }
        if (seed_unstaged > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu expert tensor seeds skipped (planned expert not staged)\n", seed_unstaged);
        }
        if (seed_check) {
            LLAMA_LOG_INFO("llama_moe_cache: seed check total: %zu expert copies verified, %zu mismatches\n", seed_checked, seed_mismatches);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, enum llama_context_type ctx_type) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, ctx_type)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

void llama_moe_cache::prepare(int64_t n_tokens) {
    pimpl->prepare(n_tokens);
}

ggml_tensor * llama_moe_cache::get_resident(const ggml_tensor * t) const {
    return pimpl->get_resident(t);
}

// smallest budget that gives every group of host-resident expert layers on dev the slots for the experts of one token
static size_t llama_moe_cache_min_size_dev(const llama_model & model, ggml_backend_dev_t dev) {
    const int32_t n_expert_used = model.hparams.n_expert_used_max();
    const size_t  alignment     = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(dev));

    // same grouping as the constructor, the budget is split by the size of the experts
    // the layers that read the same expert weights (looped layers, a whole view of a weight is the weight) count them once, as the cache does unless LLAMA_MOE_CACHE_DEDUPE=0
    const char * dedupe_env = getenv("LLAMA_MOE_CACHE_DEDUPE");
    const bool   dedupe     = dedupe_env == nullptr || strcmp(dedupe_env, "0") != 0;
    auto weights_of = [](const std::vector<ggml_tensor *> & experts) {
        std::vector<const ggml_tensor *> res;
        for (const ggml_tensor * t : experts) {
            while (t->view_src != nullptr && t->view_offs == 0 && t->view_src->type == t->type &&
                    ggml_are_same_shape(t, t->view_src) && ggml_are_same_stride(t, t->view_src)) {
                t = t->view_src;
            }
            res.push_back(t);
        }
        return res;
    };
    std::vector<std::vector<ggml_tensor *>> refs;
    std::vector<size_t> group_bytes;
    std::vector<std::vector<const ggml_tensor *>> counted; // the expert weights already counted
    size_t host_bytes = 0;
    // sized for the target context, the one fit gives the cache to: the embedded NextN/MTP layers are not cached there
    size_t il_begin = 0;
    size_t il_end   = model.layers.size();
    llama_moe_cache_layer_range(model, LLAMA_CONTEXT_TYPE_DEFAULT, il_begin, il_end);
    for (size_t il = il_begin; il < il_end; ++il) {
        auto experts = llama_moe_cache_layer_experts(model.layers[il]);
        if (experts.empty() || model.dev_layer(il) != dev ||
            !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
            continue;
        }
        auto it = std::find_if(refs.begin(), refs.end(), [&](const std::vector<ggml_tensor *> & ref) { return llama_moe_cache_same_layout(ref, experts); });
        if (it == refs.end()) {
            refs.push_back(experts);
            group_bytes.push_back(0);
            it = refs.end() - 1;
        }
        if (dedupe) {
            auto weights = weights_of(experts);
            if (std::find(counted.begin(), counted.end(), weights) != counted.end()) {
                continue;
            }
            counted.push_back(std::move(weights));
        }
        for (const ggml_tensor * t : experts) {
            group_bytes[it - refs.begin()] += ggml_nbytes(t);
            host_bytes                     += ggml_nbytes(t);
        }
    }

    size_t res = 0;
    for (size_t ig = 0; ig < refs.size(); ++ig) {
        size_t need = 0; // n_expert_used slots + the extra slot
        for (const ggml_tensor * t : refs[ig]) {
            need += GGML_PAD(t->nb[2]*(n_expert_used + 1), alignment);
        }
        res = std::max(res, (size_t) std::ceil((double) need*host_bytes/group_bytes[ig]) + 1);
    }
    return res;
}

size_t llama_model_moe_cache_min_size(const llama_model * model) {
    if (model->hparams.n_expert == 0 || model->hparams.n_expert_used_max() == 0 || model->devices.size() != 1 ||
            model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    // same devices as the cache itself
    const auto dev_type = ggml_backend_dev_type(model->devices[0].dev);
    if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return 0;
    }
    return llama_moe_cache_min_size_dev(*model, model->devices[0].dev);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::is_slot_map(const ggml_tensor * t) const {
    return pimpl->layer_of.find(t) != pimpl->layer_of.end();
}

ggml_tensor * llama_moe_cache::build_seed_ids(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    if (!pimpl->seeds(layer, g.n_tokens)) {
        return selected_experts;
    }
    ggml_tensor * res = ggml_cont(g.ctx0, selected_experts);
    ggml_set_output(res);
    g.cb(res, "ffn_moe_topk_out", layer.il);
    return res;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    const bool dev = pimpl->use_device(il, g.n_tokens);

    // the side that looks up the layers of the group in this graph, each graph that reads its experts sets it
    const int32_t ig = il >= 0 && il < (int32_t) pimpl->layers.size() ? pimpl->layers[il].ig : -1;
    const bool in_graph = ig >= 0 && pimpl->lookup_in_graph(g, ig);
    if (ig >= 0 && pimpl->groups[ig].dev.ok) {
        g.res->add_input(std::make_unique<impl::input>(pimpl.get(), ig, in_graph));
    }

    // the device lookup and the lookup within the graph never share a group (see the state on the device in the constructor)
    GGML_ASSERT(!(dev && in_graph));

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !dev && !layer.weight_before_ffn && g.loras->empty();
    // nor with the CPU expert pool, which computes the misses of the in-graph lookup instead
    cpu_part = cpu_part && !pimpl->pool_mode;
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = dev ? nullptr : pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (!dev && slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }

    if (dev && g.n_tokens <= pimpl->pool_n_tok_max) {
        const int32_t handle = pimpl->pool_layer(g, layer);
        ggml_tensor * res = handle >= 0 ? pimpl->lookup_pool(ctx0, il, ids, g.n_tokens) : nullptr;
        if (res != nullptr && ggml_backend_supports_op(pimpl->backend(il), res)) {
            ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
            g.cb(res, "ffn_moe_lookup_cpu", il);
            pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
            ggml_build_forward_expand(g.gf, res);

            llama_moe_cache_lookup lk;
            lk.il          = il;
            lk.slots       = ggml_view_2d(ctx0, res, ids->ne[0], ids->ne[1], res->nb[1], 0);
            lk.pool_lookup = res;
            lk.pool_layer  = handle;
            g.cb(lk.slots, "ffn_moe_slots", il);
            return lk;
        }
    }

    if (dev) {
        ggml_tensor * res = pimpl->lookup(ctx0, il, ids, g.n_tokens);
        if (res == nullptr || !ggml_backend_supports_op(pimpl->backend(il), res)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, res, pimpl->backend(il));
        g.cb(res, "ffn_moe_lookup", il);

        pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

        // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
        ggml_build_forward_expand(g.gf, res);

        ggml_tensor * slots = ggml_view_2d(ctx0, res, ids->ne[0], ids->ne[1], res->nb[1], 0);
        g.cb(slots, "ffn_moe_slots", il);

        return { il, slots, nullptr };
    }

    if (in_graph) {
        // the device looks up the slots and copies the missing experts from host memory: no split, the host does not read the selected experts
        // a looped layer that shares the slots of its owner is looked up as the owner, it has no cache entries of its own
        const int32_t owner = pimpl->layers[il].owner;
        // the CPU expert pool computes a share of the misses of small ubatches
        int32_t pool_handle = -1;
        if (pimpl->pool_mode && g.n_tokens <= pimpl->pool_n_tok_max) {
            pool_handle = pimpl->pool_layer(g, layer);
        }
        ggml_tensor * assign = pimpl->build_assign(ctx0, pimpl->groups[ig], owner, ids);
        if (pool_handle >= 0) {
            ggml_tensor * pool_assign = pimpl->build_assign(ctx0, pimpl->groups[ig], owner, ids, (int32_t) pimpl->cpu_share_q);
            if (ggml_backend_supports_op(pimpl->backend(il), pool_assign)) {
                assign = pool_assign;
            } else {
                pool_handle = -1;
            }
        }
        if (!ggml_backend_supports_op(pimpl->backend(il), assign)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, assign, pimpl->backend(il));
        g.cb(assign, "ffn_moe_slots", il);

        // the copies, each passes the lookup on: a matmul that takes its slots from the last one follows them all
        ggml_tensor * filled = assign;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            filled = pimpl->build_fill(ctx0, w, pimpl->get_experts(w), filled);
            ggml_backend_sched_set_tensor_backend(g.sched, filled, pimpl->backend(il));
        }

        // add the copies now, so that the matmuls of the experts follow each other in the graph as they do with a slot map
        ggml_build_forward_expand(g.gf, filled);

        ggml_tensor * book = pimpl->build_book(ctx0, pimpl->groups[ig], owner, assign);
        ggml_backend_sched_set_tensor_backend(g.sched, book, pimpl->backend(il));
        ggml_build_forward_expand(g.gf, book);

        auto plane = [&](ggml_tensor * lookup, int k) {
            return ggml_view_2d(ctx0, lookup, selected_experts->ne[0], selected_experts->ne[1], selected_experts->ne[0]*sizeof(int32_t), k*lookup->nb[1]);
        };

        if (pool_handle >= 0) {
            // one pass on the device after the copies (slot -1: the CPU's experts), the pool computes the others meanwhile
            llama_moe_cache_lookup res;
            res.il           = il;
            res.slots        = plane(filled, 0);
            res.pool_lookup  = ggml_reshape_2d(ctx0, assign, selected_experts->ne[0], 5*selected_experts->ne[1]);
            res.pool_layer   = pool_handle;
            res.pool_cpu_off = (int32_t) (4*ggml_nelements(ids));
            return res;
        }

        // two passes: the cached experts are computed while the missing ones are copied, then the copied ones
        // the rows of the experts that a pass skips must be zero: a bias would make them count for the input scale of the down projection,
        // and a LoRA adds its delta for all the selected experts
        const bool two_pass = !layer.biases && g.loras->empty();

        llama_moe_cache_lookup res;
        res.il    = il;
        res.slots = two_pass ? plane(assign, 2) : plane(filled, 0);
        if (two_pass) {
            res.slots_miss = plane(filled, 3);
        }

        return res;
    }

    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    const bool use_2p = pimpl->two_pass_host && !layer.biases && g.loras->empty() &&
        g.n_tokens <= 16 && pimpl->layers[il].slot_map_2p != nullptr;
    if (use_2p) {
        ggml_tensor * sm2p = cpu_map != nullptr ? pimpl->layers[il].slot_map_2p_cpu : pimpl->layers[il].slot_map_2p;
        ggml_tensor * slots_2p = ggml_get_rows(ctx0, sm2p, ids); // [2, n_expert_used*n_tokens]
        if (ggml_backend_supports_op(pimpl->backend(il), slots_2p)) {
            ggml_backend_sched_set_tensor_backend(g.sched, slots_2p, pimpl->backend(il));
            g.cb(slots_2p, "ffn_moe_slots", il);
            pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
            ggml_build_forward_expand(g.gf, slots_2p);

            const int64_t n_ids = ggml_nelements(ids);
            ggml_tensor * slots_hit  = ggml_cont(ctx0, ggml_view_2d(ctx0, slots_2p, 1, n_ids, slots_2p->nb[1], 0));
            ggml_tensor * slots_miss = ggml_cont(ctx0, ggml_view_2d(ctx0, slots_2p, 1, n_ids, slots_2p->nb[1], sizeof(int32_t)));
            ggml_backend_sched_set_tensor_backend(g.sched, slots_hit,  pimpl->backend(il));
            ggml_backend_sched_set_tensor_backend(g.sched, slots_miss, pimpl->backend(il));

            ggml_tensor * cpu_ids = nullptr;
            if (cpu_map != nullptr) {
                cpu_ids = ggml_get_rows(ctx0, cpu_map, ids);
                cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
            }

            llama_moe_cache_lookup res;
            res.il         = il;
            res.slots      = ggml_reshape_2d(ctx0, slots_hit,  selected_experts->ne[0], selected_experts->ne[1]);
            res.cpu_ids    = cpu_ids;
            res.slots_miss = ggml_reshape_2d(ctx0, slots_miss, selected_experts->ne[0], selected_experts->ne[1]);
            return res;
        }
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    ggml_build_forward_expand(g.gf, slots);

    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        ggml_tensor * overlap) const {
    GGML_ASSERT(lookup.slots != nullptr);

    if (lookup.pool_lookup != nullptr) {
        return pimpl->build_pool_experts(g, lookup, cur, selected_experts, build, user_data);
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.slots_miss != nullptr) {
        // the cached experts first, so that they are computed while the missing ones are copied, each pass gives zero for the other experts
        ggml_build_forward_expand(g.gf, experts);
        if (overlap != nullptr) {
            // run independent GPU work (e.g. shared expert) inside Split 3*il+1 before event_wait(dma.ready)
            ggml_build_forward_expand(g.gf, overlap);
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.slots_miss, true, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, ggml_backend_sched_t sched) {
    const bool handled = pimpl->copy(backend, src, dst, graph);
    const bool had_dma = pimpl->dma.count > 0;
    if (had_dma) {
        pimpl->dma.submit(backend, graph, sched, pimpl->h2d_batch_fn);
    }
    if (pimpl->next_pf.count) {
        pimpl->next_pf.submit(backend, pimpl->dma, had_dma, pimpl->h2d_batch_fn);
    }
    if (pimpl->cpu_pf.pending_kick) {
        pimpl->cpu_pf.pending_kick = false;
        if (pimpl->cpu_pf.mode & 1) {
            pimpl->dma.ensure_queue(backend);
            pimpl->next_pf.ensure_ready(backend);
            if (!had_dma && pimpl->dma.start) {
                ggml_backend_event_record(pimpl->dma.start.get(), backend);
            }
        }
        pimpl->cpu_pf.next_job.had_dma = had_dma;
        pimpl->cpu_pf.kick(pimpl->cpu_pf.next_job);
    }
    return handled;
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, std::vector<ggml_backend_copy_region> * regions) {
    return pimpl->copy_experts(backend, w, dst, e, last, regions);
}

void llama_moe_cache::count_batch(const ggml_tensor * w, const std::vector<ggml_backend_copy_region> & regions) {
    pimpl->count_batch(w, regions);
}

void llama_moe_cache::count_large_ubatch() {
    pimpl->n_large_ubatches++;
}

void llama_moe_cache::count_upload(const ggml_tensor * w, size_t n_experts, size_t bytes) {
    pimpl->count_upload(w, n_experts, bytes);
}

void llama_moe_cache::seed(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * dst, const std::vector<int32_t> & counts, const std::vector<bool> & staged) {
    pimpl->seed(backend, w, dst, counts, staged);
}

bool llama_moe_cache::seed_check() const {
    return pimpl->seed_check;
}

void llama_moe_cache::seed_verify() {
    pimpl->seed_verify();
}

void llama_moe_cache::warm() {
    pimpl->warm();
}

void llama_moe_cache::seed_end() {
    pimpl->seed_end();
}

void llama_moe_cache::set_seed_counts(const ggml_tensor * w, const std::vector<int32_t> & counts) {
    pimpl->set_seed_counts(w, counts);
}

const std::vector<int32_t> * llama_moe_cache::get_seed_counts(const ggml_tensor * w) const {
    return pimpl->get_seed_counts(w);
}

void llama_moe_cache::clear_seed_counts() {
    pimpl->clear_seed_counts();
}

bool llama_moe_cache::has_seed_counts() const {
    return pimpl->has_seed_counts();
}

llama_moe_cache_stats llama_moe_cache::get_stats(bool read_device) const {
    const auto & s = pimpl->stats_small;
    const auto & l = pimpl->stats_large;
    const auto   d = read_device ? pimpl->device_stats(true) : pimpl->device_last;
    return { s.hits + l.hits + d.hits, s.misses + l.misses + d.misses, s.bytes + l.bytes + d.bytes };
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

bool llama_moe_cache::direct_io() const {
    return pimpl->reader != nullptr;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
}

void llama_moe_cache::vram_lend() {
    pimpl->vram_lend();
}

void llama_moe_cache::vram_reclaim() {
    pimpl->vram_reclaim();
}

bool llama_moe_cache::prefill_prepare_enabled() const {
    return pimpl->prefill_prep_enabled;
}

void llama_moe_cache::record_prefill_routes(const std::vector<std::pair<int32_t, ggml_tensor *>> & route_ids) {
    pimpl->record_prefill_routes(route_ids);
}

void llama_moe_cache::clear_prefetch_ids() const {
    for (auto & l : pimpl->layers) {
        l.prefetch_ids = nullptr;
        l.prefetch_act = nullptr;
    }
}

void llama_moe_cache::set_prefetch_ids(int32_t il, ggml_tensor * ids) const {
    if (il >= 0 && (size_t) il < pimpl->layers.size()) {
        pimpl->layers[il].prefetch_ids = ids;
    }
}

void llama_moe_cache::set_prefetch_act(int32_t il, ggml_tensor * act) const {
    if (il >= 0 && (size_t) il < pimpl->layers.size()) {
        pimpl->layers[il].prefetch_act = act;
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
