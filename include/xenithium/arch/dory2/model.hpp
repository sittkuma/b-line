#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/dory2/config.hpp"
#include "xenithium/core/batch_engine.hpp"
#include <sycl/sycl.hpp>
#include "xenithium/server/server.hpp"

namespace xenithium::engram_graft { class GraftLayer; }

namespace xenithium::arch::dory2 {

// Optional post-backbone visual cross-attention readout hook (runs strictly between
// model.norm_f and lm_head when an image is active; zero overhead on text-only turns).
struct PostVisionHook {
  virtual ~PostVisionHook() = default;
  virtual bool slot_has_image(int slot) const = 0;
  virtual void apply_post_norm_f(sycl::queue &q, int slot, void *h_norm_bf16, int rows, int hidden) const = 0;
  virtual void on_slot_reset(int slot) const { (void)slot; }
  // Inspect prefill tokens for virtual image handle tokens (>= vocab); when draft_only==false,
  // clears slot state on pos0==0 and binds image KVs. Returns count of substituted tokens (>0 fills clean_out).
  virtual int on_prefill_tokens(int slot, int pos0, const int32_t *tokens, int rows, bool draft_only,
                                std::vector<int32_t> &clean_out) const {
    (void)slot; (void)pos0; (void)tokens; (void)rows; (void)draft_only; (void)clean_out;
    return 0;
  }
  virtual void on_verify_begin(int slot) const { (void)slot; }
  virtual void on_verify_accept(int slot, int keep) const { (void)slot; (void)keep; }
};

struct ModelOptions {
  std::string model_dir;
  int card = 0;
  int max_ctx = 32768;
  int slots = 8;
  int batch = 512;
  int kv_bytes = 1;  // 1 = int4 asym-g32 (1.65 GiB @ 256K last_loop), 0 = int8
  int num_loops = 4;  // elastic 1..4 (default 4)
  KvMode kv_mode = KvMode::last_loop;  // last_loop (2.5x smaller KV) or per_loop
  bool loop_draft = false;  // zero-extra-weight K=1 -> K=num_loops self-speculation
  int draft_depth = 4;      // 1..7 (clamped)
  bool graphs = true;
  bool stream_l2 = true;
  double prefix_gib = 0;    // host memory for the prefix cache's snapshots (0 = no prefix cache; one slot only)
};

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  server::Device device() const;
  std::vector<server::Device> devices() const;
  sycl::queue *queue() const;
  std::string drafter_name() const;

  void set_engram_graft(engram_graft::GraftLayer *graft, int insertion_layer = 1);
  void set_post_vision_hook(const PostVisionHook *hook);

  // core::StepModel interface
  int64_t capacity() const override;
  int64_t vocab() const override;
  int slots() const override;
  int max_rows() const override;
  int prefill_chunk() const override;

  void begin(int slot) override;
  int max_loops() const override;  // --dory-loops, with one slot (a step runs its slots together, with one loop count)
  void set_loops(int slot, int loops) override;
  // The prefix cache (core:StepModel), with one slot: the KV rows stay where they are, a snapshot holds the recurrent states
  int snap_capacity() const override;
  int snap_align() const override { return 64; }
  bool prefix_strict() const override { return false; }  // the draft pass keeps no row that depends on the next token
  int snap_save(int slot) override;
  void snap_restore(int slot, int id) override;
  void snap_free(int id) override;
  bool snap_live(int slot) const override;
  void resume(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;

  // Zero-extra-weight self-speculative loop_draft (K=1 draft -> K=num_loops verify)
  int draft_depth(int sequences) const override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void draft_sampling(int slot, uint64_t key, uint64_t pos, float inv_t) override;
  void verify(const std::vector<SpecSeg> &segs) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &a) override;

  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override { return sample_gpu(1, &req, &out); }

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::dory2
