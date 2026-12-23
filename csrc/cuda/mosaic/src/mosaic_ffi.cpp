#include "mosaic_engine.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace vprot::mosaic;

namespace {

using CpuF32 = nb::ndarray<float, nb::numpy, nb::c_contig, nb::device::cpu>;

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Native CUDA differentiable AF3-lineage (Boltz-2 / OpenFold3 / Protenix-2) trunk + XLA FFI for vprot-mosaic";

  nb::class_<LossConfig>(m, "LossConfig")
      .def(nb::init<>())
      .def_rw("w_bt_contact", &LossConfig::w_bt_contact)
      .def_rw("w_within_contact", &LossConfig::w_within_contact)
      .def_rw("w_rg", &LossConfig::w_rg)
      .def_rw("w_helix", &LossConfig::w_helix)
      .def_rw("w_plddt", &LossConfig::w_plddt)
      .def_rw("w_within_pae", &LossConfig::w_within_pae)
      .def_rw("w_bt_pae", &LossConfig::w_bt_pae)
      .def_rw("w_iptm", &LossConfig::w_iptm)
      .def_rw("bt_max_d", &LossConfig::bt_max_d)
      .def_rw("bt_top_k", &LossConfig::bt_top_k)
      .def_rw("within_max_d", &LossConfig::within_max_d)
      .def_rw("within_min_sep", &LossConfig::within_min_sep)
      .def_rw("within_top_k", &LossConfig::within_top_k)
      .def_rw("helix_max_d", &LossConfig::helix_max_d)
      .def_rw("helix_target", &LossConfig::helix_target);

  m.def("load_bundle", [](const std::string& bundle_dir, const std::string& family) {
    global_ffi_engine().load_bundle(bundle_dir, family);
    ModelInfo inf = global_ffi_engine().info();
    nb::dict d;
    d["family"] = inf.family;
    d["bundle_dir"] = inf.bundle_dir;
    d["msa_blocks"] = inf.msa_blocks;
    d["pairformer_blocks"] = inf.pairformer_blocks;
    d["pair_dim"] = inf.pair_dim;
    d["single_dim"] = inf.single_dim;
    d["msa_dim"] = inf.msa_dim;
    d["target_feat_dim"] = inf.target_feat_dim;
    d["distogram_bins"] = inf.distogram_bins;
    d["confidence_blocks"] = inf.confidence_blocks;
    d["has_confidence"] = inf.has_confidence;
    d["total_params"] = inf.total_params;
    return d;
  }, nb::arg("bundle_dir"), nb::arg("family") = "boltz2");

  m.def("model_info", []() {
    ModelInfo inf = global_ffi_engine().info();
    nb::dict d;
    d["loaded"] = inf.loaded;
    d["family"] = inf.family;
    d["bundle_dir"] = inf.bundle_dir;
    d["msa_blocks"] = inf.msa_blocks;
    d["pairformer_blocks"] = inf.pairformer_blocks;
    d["pair_dim"] = inf.pair_dim;
    d["single_dim"] = inf.single_dim;
    d["distogram_bins"] = inf.distogram_bins;
    d["total_params"] = inf.total_params;
    return d;
  });

  m.def("set_precision", [](bool fast_bf16) {
    global_ffi_engine().set_precision(fast_bf16);
  }, nb::arg("fast_bf16"));

  m.def("set_deterministic", [](bool det) {
    global_ffi_engine().set_deterministic(det);
  }, nb::arg("det"));

  m.def("prepare_complex", [](int binder_length,
                              const std::string& target_sequence,
                              const std::vector<int>& epitope_0based) {
    global_ffi_engine().prepare_complex(binder_length, target_sequence, epitope_0based);
  }, nb::arg("binder_length"), nb::arg("target_sequence"), nb::arg("epitope_0based") = std::vector<int>{});

  m.def("eval_loss_and_grad", [](CpuF32 x_binder,
                                 int recycles,
                                 const LossConfig& loss_cfg,
                                 bool return_distogram) {
    if (x_binder.ndim() != 2 || x_binder.shape(1) != kNumAA) {
      throw std::invalid_argument("x_binder must have shape (Lb, 20) float32");
    }
    const size_t Lb = x_binder.shape(0);
    auto* grad_buf = new float[Lb * kNumAA];
    nb::capsule grad_owner(grad_buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });

    StepMetrics met{};
    if (!return_distogram) {
      met = global_ffi_engine().eval_loss_and_grad(x_binder.data(), recycles, loss_cfg, grad_buf, nullptr);
    } else {
      // Caller must have called prepare_complex; retrieve L from target + Lb via temporary query?
      // Actually we don't know L here unless we pass it or compute it; keep simple when return_distogram=false.
      met = global_ffi_engine().eval_loss_and_grad(x_binder.data(), recycles, loss_cfg, grad_buf, nullptr);
    }

    size_t gshape[2] = {Lb, static_cast<size_t>(kNumAA)};
    nb::ndarray<nb::numpy, float, nb::shape<-1, 20>> grad_arr(grad_buf, 2, gshape, grad_owner);

    nb::dict info;
    info["total_loss"] = met.total_loss;
    info["bt_contact"] = met.bt_contact;
    info["within_contact"] = met.within_contact;
    info["rg_loss"] = met.rg_loss;
    info["helix_loss"] = met.helix_loss;
    info["distogram_iptm_proxy"] = met.distogram_iptm_proxy;
    info["mean_plddt"] = met.mean_plddt;
    info["mean_iptm"] = met.mean_iptm;
    info["fwd_ms"] = met.fwd_ms;
    info["bwd_ms"] = met.bwd_ms;
    return nb::make_tuple(info, grad_arr);
  }, nb::arg("x_binder"), nb::arg("recycles") = 1, nb::arg("loss_cfg") = LossConfig{}, nb::arg("return_distogram") = false);

  m.def("trim", []() {
    return global_ffi_engine().trim();
  });

  m.def("vmm_stats", []() {
    VmmStats st = global_ffi_engine().vmm_stats();
    nb::dict d;
    d["active"] = st.active;
    d["mapped_bytes"] = st.mapped_bytes;
    d["high_bytes"] = st.high_bytes;
    d["reserved_bytes"] = st.reserved_bytes;
    return d;
  });

  m.def("af3_fwd_ffi_capsule", []() {
    return nb::capsule(get_mosaic_af3_fwd_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });

  m.def("af3_bwd_ffi_capsule", []() {
    return nb::capsule(get_mosaic_af3_bwd_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });
}
