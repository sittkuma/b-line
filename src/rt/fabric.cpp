// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/rt/fabric.hpp"

#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "xenithium/rt/card.hpp"
#include "xenithium/rt/device.hpp"

namespace xenithium {

sycl::property_list Fabric::queue_props(bool profiling) {
  // XEN_QUEUE_PRIORITY=low: the engine's work yields to other users of the GPU, e.g. the desktop an integrated GPU draws
  const char *prio = std::getenv("XEN_QUEUE_PRIORITY");
  if (prio && std::strcmp(prio, "low") == 0) {
    using low = sycl::ext::oneapi::property::queue::priority_low;
    if (profiling) return sycl::property_list{sycl::property::queue::in_order(), low(), sycl::property::queue::enable_profiling()};
    return sycl::property_list{sycl::property::queue::in_order(), low()};
  }
  if (profiling) return sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
  return sycl::property_list{sycl::property::queue::in_order()};
}

Fabric::Fabric(const l0::Loader &loader, std::vector<size_t> ranks, bool profiling, std::optional<util::P2pMode> p2p_mode,
               std::optional<util::TopoScope> topo_scope)
    : ranks_(std::move(ranks)),
      profiling_(profiling),
      p2p_mode_(p2p_mode ? *p2p_mode : util::p2p_mode_from_env()),
      topo_scope_(topo_scope ? *topo_scope : util::topo_scope_from_env()),
      host_tuning_(util::host_tuning_from_env()) {
  // one device = a single-card deployment (no peer link: alloc_mailbox makes nothing resident elsewhere)
  if (ranks_.empty()) throw std::runtime_error("fabric: no device");
  for (size_t r : ranks_)  // e.g. TP2 on a one-card host: name it, not an out_of_range from the device table
    if (r >= loader.size())
      throw std::runtime_error("fabric: device " + std::to_string(r) + " requested, " + std::to_string(loader.size()) + " visible (" +
                               std::to_string(ranks_.size()) + " card(s) needed)");

  // name every card (and refuse a bad XEN_EMU_CARD / XEN_LAUNCH_PROFILE) before anything is allocated on it
  std::vector<std::string> bdfs;
  bdfs.reserve(ranks_.size());
  std::vector<l0::DeviceInfo> infos;
  for (size_t r : ranks_) {
    const l0::DeviceInfo info = loader.info(r);
    rt::log_card(r, info);
    infos.push_back(info);
    bdfs.push_back(info.has_pci ? info.pci_bdf() : std::string());
  }
  const std::vector<rt::LaunchProfile> profiles = rt::resolve_launch_profiles(infos);
  topo_ = util::PciTopology::probe(bdfs);
  spin_backoff_ = util::spin_backoff_from_env(host_staged());
  if (ranks_.size() > 1 && (p2p_mode_ != util::P2pMode::Peer || spin_backoff_ != 0 || host_tuning_.any())) {
    std::fprintf(stderr, "fabric: transport %s, spin_backoff=%u cycles, host_tuning=%s\n",
                 topo_.describe(p2p_mode_, topo_scope_).c_str(), spin_backoff_, util::describe_host_tuning(host_tuning_).c_str());
  }

  for (size_t r : ranks_) {
    devs_.push_back(loader.device(r));
    sdevs_.push_back(find_sycl_device(loader.device(r)));
  }
  for (size_t i = 0; i < sdevs_.size(); ++i) rt::install_launch_profile(sdevs_[i], profiles[i]);

  // One SYCL context over all ranks (the only way a kernel may later touch a
  // peer-written buffer); Level Zero borrows its native handle.
  sctx_ = std::make_unique<sycl::context>(sdevs_);
  ctx_ = l0::Context::borrow(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_));

  // One SYCL context per card over that same native context (see card_context in the header: the runtime's fast kernel
  // cache leaks host RAM on every launch when one SYCL context holds both cards). A one-card fabric keeps sctx_.
  const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*sctx_);
  cctx_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    if (sdevs_.size() == 1) {
      cctx_.push_back(*sctx_);
    } else {
      cctx_.push_back(sycl::make_context<sycl::backend::ext_oneapi_level_zero>(
          {native, {sdevs_[i]}, sycl::ext::oneapi::level_zero::ownership::keep}));
    }
  }

  const sycl::property_list props = queue_props(profiling_);
  compute_.reserve(sdevs_.size());
  copy_.reserve(sdevs_.size());
  for (size_t i = 0; i < sdevs_.size(); ++i) {
    compute_.emplace_back(cctx_[i], sdevs_[i], props);
    const l0::QueueFamily fam = l0::query_queue_families(devs_[i]);
    copy_.emplace_back(ctx_.handle(), devs_[i], static_cast<uint32_t>(fam.copy), "copy");
  }
}

void *Fabric::alloc_mailbox(size_t r, size_t bytes) {
  if (devs_.size() > 1 && host_staged()) return ctx_.alloc(bytes, l0::MemKind::Host, nullptr);
  void *p = ctx_.alloc(bytes, l0::MemKind::DevicePeer, devs_.at(r));  // uncompressed (header)
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r) continue;
    if (zeContextMakeMemoryResident(ctx_.handle(), devs_[o], p, bytes) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error(util::peer_residency_failure("a mailbox", topo_.link(r, o), topo_.paths.at(r).endpoint, topo_.paths.at(o).endpoint));
    }
  }
  if (devs_.size() > 1) {  // the export (header): after the residency, as measured
    ze_ipc_mem_handle_t h{};
    if (zeMemGetIpcHandle(ctx_.handle(), p, &h) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeMemGetIpcHandle failed for a mailbox");
    }
    exported_.emplace(p, h);
  }
  return p;
}

void *Fabric::alloc_pair_mailbox(size_t r, size_t partner, size_t bytes) {
  if (r >= devs_.size() || partner >= devs_.size()) throw std::out_of_range("fabric: pair mailbox rank out of range");
  if (p2p_mode_ == util::P2pMode::Peer) return alloc_mailbox(r, bytes);  // the default: exactly the mailbox as before
  if (devs_.size() > 1 && !direct_peer(r, partner)) return ctx_.alloc(bytes, l0::MemKind::Host, nullptr);
  void *p = ctx_.alloc(bytes, l0::MemKind::DevicePeer, devs_.at(r));
  if (partner != r && partner < devs_.size()) {
    if (zeContextMakeMemoryResident(ctx_.handle(), devs_[partner], p, bytes) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error(util::peer_residency_failure("a pair mailbox", topo_.link(r, partner), topo_.paths.at(r).endpoint, topo_.paths.at(partner).endpoint));
    }
    ze_ipc_mem_handle_t h{};
    if (zeMemGetIpcHandle(ctx_.handle(), p, &h) != ZE_RESULT_SUCCESS) {
      release(p);
      throw std::runtime_error("fabric: zeMemGetIpcHandle failed for a pair mailbox");
    }
    exported_.emplace(p, h);
  }
  return p;
}

void *Fabric::alloc_stage(size_t r, size_t bytes) {
  if (devs_.size() > 1 && host_staged()) return ctx_.alloc(bytes, l0::MemKind::Host, nullptr);
  return alloc(r, bytes);
}

void Fabric::ready_for_peer_copies(size_t r, std::span<void *const> ps) {
  // Ready only from ranks `o` that have direct_peer(o, r) enabled. In host mode (or switch-only topo on a switchless
  // host), no rank qualifies and we skip completely; in intra-RC topo mode, only the intra-RC partner readies `r`'s
  // buffers, never issuing any cross-RC GPU-to-GPU copy.
  if (devs_.size() <= 1 || p2p_mode_ == util::P2pMode::Host) return;
  bool any_direct = false;
  for (size_t o = 0; o < devs_.size(); ++o)
    if (o != r && direct_peer(o, r)) {
      any_direct = true;
      break;
    }
  if (!any_direct) return;
  compute(r).wait();
  const auto free_line = [this](void *line) { release(line); };
  for (size_t o = 0; o < devs_.size(); ++o) {
    if (o == r || !direct_peer(o, r)) continue;
    // a line on the copying card: each p's first bytes go there and come back unchanged (in order on q)
    const std::unique_ptr<void, decltype(free_line)> line(alloc(o, kPeerCopyReadyBytes), free_line);
    sycl::queue &q = compute(o);
    for (void *p : ps) {
      if (!p) continue;
      q.memcpy(line.get(), p, kPeerCopyReadyBytes);
      q.memcpy(p, line.get(), kPeerCopyReadyBytes);
    }
    q.wait();
  }
}

void Fabric::release(void *ptr) {
  if (auto it = exported_.find(ptr); it != exported_.end()) {
    (void)zeMemPutIpcHandle(ctx_.handle(), it->second);
    exported_.erase(it);
  }
  ctx_.free(ptr);
}

void Fabric::drain() noexcept {
  for (sycl::queue &q : compute_) {
    try {
      q.wait();
    } catch (...) {
    }
  }
  for (l0::Queue &q : copy_) {
    try {
      if (q.handle() && q.pending()) q.wait();  // settle() is private; wait() is the same sync when work is pending
    } catch (...) {
    }
  }
}

Fabric::~Fabric() noexcept {
  drain();
  if (ctx_.handle()) {
    for (const auto &kv : exported_) (void)zeMemPutIpcHandle(ctx_.handle(), kv.second);
  }
  exported_.clear();
}

bool Fabric::can_access(size_t from, size_t to) const {
  ze_bool_t can = 0;
  if (zeDeviceCanAccessPeer(ze_device(from), ze_device(to), &can) != ZE_RESULT_SUCCESS) return false;
  return can != 0;
}

uint32_t Fabric::p2p_flags(size_t from, size_t to) const {
  ze_device_p2p_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES;
  if (zeDeviceGetP2PProperties(ze_device(from), ze_device(to), &props) != ZE_RESULT_SUCCESS) return 0;
  return props.flags;
}

}  // namespace xenithium
