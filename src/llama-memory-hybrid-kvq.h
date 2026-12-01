#pragma once

#include "llama-ext.h"
#include "llama-kvq-fit.h"
#include "llama-kvq-store.h"
#include "llama-memory-hybrid.h"

#include <memory>
#include <vector>

//
// llama_memory_hybrid_kvq
//

// llama_memory_hybrid plus the packed two-tier state (llama_kvq_store), created by llama_memory_kvq_fit_enable
// tail (fit mode): the attention cache is a ring of tail cells, the positions of the coarse region are removed from it

// packed mode: a ubatch of up to max_batch tokens attends through ggml_kvq_attn, if there are coarse rows
// the ring has no coarse rows: always packed, unless the host store has rows after the coarse region (they are not in the ring)
static inline bool llama_kvq_use_packed(const llama_kvq_params & p, uint32_t n_tokens, int32_t n_coarse, int32_t n_host) {
    return p.enabled && n_tokens <= (uint32_t) p.max_batch && n_coarse > 0 && n_host == n_coarse;
}

class llama_memory_hybrid_kvq : public llama_memory_hybrid {
public:
    llama_memory_hybrid_kvq(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                 uint32_t   n_tail,
                     bool   swa_full = false,
                 uint32_t   n_ubatch = 0);

    ~llama_memory_hybrid_kvq() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    // the reserve of the packed decode graph: n_streams() sequences of max_batch tokens each, every coarse region at its largest
    // (0 if the packed path has one stream only, or no store)
    llama_memory_context_ptr init_full_packed();
    uint32_t                 n_packed_streams() const;

    // the packed rows cannot be shifted
    bool get_can_shift() const override;

    // fit mode: the fitted chunks are dropped, the mode stays on
    void clear(bool data) override;

    // packed: the coarse region cannot be removed
    // fit mode: the end of the sequence only, see llama_kvq_fit_params; the rows before p0 that leave the coarse region stay in the host store
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;

    // Internal rollback uses cache rows, including a failed ubatch inside an image.
    bool seq_rm_rows(llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // fit mode: seq_rm of the end per sequence (seq_id -1: every sequence), seq_keep empties the other sequences
    // seq_cp copies a whole sequence (complete chunk pages shared by reference, the last page copied; a range aborts), seq_add and seq_div abort in two-tier mode
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    // the whole sequence like seq_cp, but all or nothing: false (nothing changed) if the pool has no pages for the copy of the last page(s)
    bool seq_cp_try(llama_seq_id seq_id_src, llama_seq_id seq_id_dst);
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add (llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;

    // tail: the ring is empty when the sequence ends with the rows of the host store
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // fit mode: the state of one sequence (see state_write in the .cpp; seq_id -1: sequence 0, with several sequences an id is needed), the save waits for the jobs in flight
    // the partial state is the recurrent one; other two-tier modes: a state write or read of the K/V throws
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_kvq specific API
    //

    bool set_params(const llama_kvq_params & params);

    const llama_kvq_params & get_params() const { return params; }

    bool fit_enable(const llama_kvq_fit_params & fparams, const llama_kvq_params & params);

    // fit mode, the decode thread before each ubatch of n_tokens tokens of sequence seq (see llama_kvq_fitter::poll)
    void fit_poll(llama_seq_id seq, uint32_t n_tokens);
    // the end of a prompt of the sequence, see llama_memory_kvq_fit_wait
    bool fit_wait(llama_seq_id seq);
    bool fit_get_progress(llama_seq_id seq, llama_kvq_fit_progress & out) const;
    bool fit_set_hold(bool hold);

    // nullptr if the model has no SWA layers
    llama_kv_cache * get_mem_swa() const { return mem_swa.get(); }

    uint32_t get_swa_direct_max() const { return swa_direct_max; }

    // nullptr before fit_enable
    llama_kvq_store * get_store() const { return store.get(); }

    // the statistics nodes that the fit mode adds to every graph: 0 none, 1 queries, 2 queries and gates (for the reserve)
    int32_t fit_graph_kind() const;

    // the backends of the context
    void set_backends(const std::vector<ggml_backend_t> & backends);

    // ggml_backend_sched copy callback, see llama_kvq_store::copy
    bool sched_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // fit mode: the scratch, for a reserve graph (the fitter and the packed path share its memory)
    bool prompt_bufs_alloc();

    // the context: switch to the buffers of the generation phase, called by fit_wait before the device codes are allocated
    void set_tg_cb(std::function<void()> cb) { tg_cb = std::move(cb); }

private:
    // seq_cp (try_pages false: aborts when the pool has no page) and seq_cp_try
    bool seq_cp_impl(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1, bool try_pages);

    std::function<void()> tg_cb;

    const llama_model & model;

    const uint32_t  n_ctx_max; // positions of the context
    const llama_pos rel_keep;  // trailing positions kept precise in the ring for relative-position bias (0 if none)
    std::unique_ptr<llama_kv_cache> mem_swa;
    uint32_t n_swa_win      = 0;
    uint32_t swa_direct_max = UINT32_MAX; // ubatches larger than this use per-layer SWA scratch in prefill

    // the state of one sequence (one per sequence of the memory, sized in fit_enable)
    struct seq_state {
        // Empty for text-only sequences. Pending batch rows can follow the live cache rows.
        std::vector<std::array<llama_pos, 3>> pos_rope;
        // tail: the positions [0, n_released) are not in the ring (their rows are in the host store)
        llama_pos n_released = 0;

        int32_t n_tail_wait = 0;
        double  t_tail_wait = 0.0;
        int32_t n_fold      = 0;
        double  t_fold      = 0.0;
        int32_t n_settle    = 0;
        double  t_settle    = 0.0;
    };
    std::vector<seq_state> seqs;

    int32_t fold_every  = 0; // LLAMA_KVQ_FOLD_EVERY (test knob): fold the reply rows when this many follow the coarse region

    // positions in the sequence: the ring, or the host store when the ring is empty
    llama_pos n_pos(llama_seq_id seq) const;

    bool map_positions(llama_batch_allocr & balloc, const std::vector<llama_seq_id> & bseq);
    llama_pos pos_logical(llama_seq_id seq, llama_pos row) const;
    llama_pos pos_cache(llama_seq_id seq, llama_pos pos) const;

    // positions eligible for coarse fit (keeps the trailing rel_keep positions precise in the ring)
    llama_pos n_fit(llama_pos n) const { return rel_keep > 0 ? std::max<llama_pos>(0, n - rel_keep) : n; }

    // tail: removes the rows of the host store of the sequence from the ring
    void tail_release(llama_seq_id seq);

    // tail: host store rows [p_lo, p_hi) of the sequence back into the ring, the host store ends at p_lo
    bool tail_restore(llama_seq_id seq, llama_pos p_lo, llama_pos p_hi);

    // the layout of the positions [0, n) of the sequence (llama_kvq_fitter::settle), the rows after its coarse region in the ring
    // end: the end of a prompt, the decode phase starts during the fit (see tg_cb)
    bool settle(llama_seq_id seq, llama_pos n, bool end = false);

    // tail: before the batch is placed: the room in the ring for its positions (large batches: the jobs of the complete chunks, then
    // a spill of the ring rows to the host store; small batches: the jobs in flight are added first, a fold at a position set by p0)
    // sequence seq with its n_tokens tokens of the batch (a ubatch is one sequence, see init_batch)
    bool tail_wait(const llama_batch_allocr & balloc, llama_seq_id seq, uint32_t n_tokens);

    // the sequence holds nothing: its ring cells and recurrent cell, jobs, coarse region, host rows and pages
    void seq_clear(llama_seq_id seq);

    // throws if the K/V state cannot be saved or loaded
    void state_check(llama_seq_id seq_id, llama_state_seq_flags flags) const;

    std::vector<ggml_backend_t> backends;

    // the fitter uses the store
    std::unique_ptr<llama_kvq_store>  store;
    std::unique_ptr<llama_kvq_fitter> fitter;

    llama_kvq_params params;
};

class llama_memory_hybrid_kvq_context : public llama_memory_hybrid_context {
public:
    // used for errors
    explicit llama_memory_hybrid_kvq_context(llama_memory_status status);

    // used to create a full-cache context, two-tier mode is off (fit mode: the store is set, for the statistics nodes of the reserve)
    explicit llama_memory_hybrid_kvq_context(llama_memory_hybrid_kvq * mem);

    // used to create the full-cache context of the packed decode reserve (two-tier mode is on, see init_full_packed)
    llama_memory_hybrid_kvq_context(llama_memory_hybrid_kvq * mem, bool packed_reserve);

    // used to create an update context
    llama_memory_hybrid_kvq_context(
            llama_memory_hybrid_kvq * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_kvq_context(
            llama_memory_hybrid_kvq * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_swa,
          std::vector<llama_ubatch>   ubatches,
          std::vector<llama_ubatch>   ubatches_swa,
            std::vector<llama_pos>    swa_purge_before,
              std::vector<uint8_t>    swa_scratch_flags);

    bool next()  override;
    bool apply() override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_kvq_context specific API
    //

    const llama_kvq_params & get_params() const { return params; }

    // the packed decode reserve: the graph is built for the largest coarse region of every stream, nothing is executed
    bool packed_reserve() const { return is_packed_reserve; }

    // nullptr if the model has no SWA layers
    const llama_kv_cache_context * get_swa() const;

    // nullptr if not enabled
    llama_kvq_store * get_store() const { return store; }

    // tail: mask F16 [n_coarse + n_kv, n_tokens] over the coarse rows (kept) and the ring cells (causal by position)
    // early (if not null): the same without the positions of the ubatch and later
    // the ubatch is S sequences of L tokens (equal split): mask F16 [n_coarse_max + n_kv, L, 1, S], n_coarse_s the coarse rows of each
    void set_input_kvq_ring(ggml_tensor * mask, ggml_tensor * early, const llama_ubatch * ubatch, const std::vector<int32_t> & n_coarse_s) const;

    // tail-only masks [n_kv, L, 1, S] (F16) and cell positions [n_kv, S] (I32) for relative-position bias ring attention
    void set_input_kvq_ring_tail(ggml_tensor * mask, ggml_tensor * early, ggml_tensor * kpos, const llama_ubatch * ubatch, const std::vector<int32_t> & n_coarse_s) const;

    // tail: mask F16 [n_rows - r0, n_tokens] over the scratch rows [r0, n_rows), row r = position r: the rows of the host store [0, n_host) kept, the others causal if the ring has them
    void set_input_kvq_scr(ggml_tensor * mask, const llama_ubatch * ubatch, int32_t n_host, int64_t r0) const;

    // scratch key positions I32 [n_rows - r0, 1] for position-based masking: row r -> r if in host store or ring, else INT32_MAX
    void set_input_kvq_scr_pos(ggml_tensor * kpos, const llama_ubatch * ubatch, int32_t n_host, int64_t r0) const;

    // per-layer SWA scratch during large-ubatch prefill (compact mem_swa holds only n_swa + 256 cells)
    bool     swa_is_scratch(const llama_ubatch & ubatch) const;
    uint32_t swa_old_n(const llama_ubatch & ubatch) const;
    void     set_input_swa_scratch(ggml_tensor * mask, ggml_tensor * kpos, const llama_ubatch * ubatch, uint32_t n_swa) const;

    // packed mode: the ubatch does not take the packed path (prompt ubatches; small ones after a rollback into the coarse region)
    bool prompt_path(const llama_ubatch & ubatch) const;

    // fit mode, a packed ubatch: the device codes (llama_kvq_store::codes_alloc), after the context switched its compute buffers
    bool codes_alloc(const llama_ubatch & ubatch) const;

private:
    const llama_kv_cache * kv_attn = nullptr;

    llama_memory_context_ptr ctx_swa;

    // batch processing context only
    llama_memory_hybrid_kvq * mem_kvq = nullptr;

    const llama_kvq_params params;

    bool is_packed_reserve = false;

    llama_kvq_store * store = nullptr;

    uint32_t swa_direct_max = UINT32_MAX;
    size_t   i_cur_swa      = 0;
    uint32_t swa_old_n_cur  = 0;
    std::vector<llama_pos> swa_purge_before;
    std::vector<uint8_t>   swa_scratch_flags;
    std::vector<int32_t>   swa_old_pos_cur;

    const llama_memory_status status;
};
