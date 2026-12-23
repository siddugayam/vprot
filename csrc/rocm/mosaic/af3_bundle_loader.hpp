#pragma once

#include "hip_compat.hpp"
#include "af3_weights.h"

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vprot {
namespace mosaic {
namespace rocm_bundle {

struct HipSlice {
  void* d_ptr = nullptr;
  size_t bytes = 0;

  bool valid() const { return d_ptr != nullptr && bytes > 0; }

  template <typename T>
  T* ptr() const {
    return reinterpret_cast<T*>(d_ptr);
  }

  HipSlice subslice(size_t byte_off, size_t byte_len) const {
    return HipSlice{reinterpret_cast<uint8_t*>(d_ptr) + byte_off, byte_len};
  }
};

struct HipBuffer {
  void* d_ptr = nullptr;
  size_t bytes = 0;

  HipBuffer() = default;
  ~HipBuffer() { release(); }
  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&& o) noexcept : d_ptr(o.d_ptr), bytes(o.bytes) {
    o.d_ptr = nullptr;
    o.bytes = 0;
  }
  HipBuffer& operator=(HipBuffer&& o) noexcept {
    if (this != &o) {
      release();
      d_ptr = o.d_ptr;
      bytes = o.bytes;
      o.d_ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }

  bool valid() const { return d_ptr != nullptr && bytes > 0; }

  void allocate(size_t nbytes) {
    release();
    size_t sz = std::max<size_t>(nbytes, 256);
    HIP_CHECK(hipMalloc(&d_ptr, sz));
    bytes = sz;
  }

  void release() {
    if (d_ptr) {
      (void)hipFree(d_ptr);
      d_ptr = nullptr;
      bytes = 0;
    }
  }

  HipSlice slice(size_t byte_off = 0, size_t byte_len = 0) const {
    size_t len = (byte_len == 0) ? (bytes > byte_off ? bytes - byte_off : 0) : byte_len;
    return HipSlice{reinterpret_cast<uint8_t*>(d_ptr) + byte_off, len};
  }
};

struct ZIn {
  const void* src;
  size_t size;
  size_t pos;
};
struct ZOut {
  void* dst;
  size_t size;
  size_t pos;
};

struct ZstdApi {
  void* (*create)() = nullptr;
  size_t (*init)(void*) = nullptr;
  size_t (*step)(void*, ZOut*, ZIn*) = nullptr;
  unsigned (*isError)(size_t) = nullptr;
  const char* (*errName)(size_t) = nullptr;
  size_t (*release)(void*) = nullptr;
};

inline const ZstdApi& zstd_api(const std::string& what) {
  static ZstdApi api = [&]() {
    ZstdApi a{};
    void* lib = dlsym(RTLD_DEFAULT, "ZSTD_createDStream") ? RTLD_DEFAULT : nullptr;
    const char* candidates[] = {
        "libzstd.so.1",
        "libzstd.so",
        "/usr/lib64/libzstd.so.1",
        "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
    };
    for (const char* name : candidates) {
      if (lib) break;
      lib = dlopen(name, RTLD_NOW);
    }
    if (!lib) {
      throw std::runtime_error("Reading " + what + " requires libzstd (libzstd.so.1)");
    }
    auto sym = [&](const char* n) -> void* {
      void* p = dlsym(lib, n);
      if (!p) throw std::runtime_error(std::string("libzstd missing symbol: ") + n);
      return p;
    };
    a.create = reinterpret_cast<void* (*)()>(sym("ZSTD_createDStream"));
    a.init = reinterpret_cast<size_t (*)(void*)>(sym("ZSTD_initDStream"));
    a.step = reinterpret_cast<size_t (*)(void*, ZOut*, ZIn*)>(sym("ZSTD_decompressStream"));
    a.isError = reinterpret_cast<unsigned (*)(size_t)>(sym("ZSTD_isError"));
    a.errName = reinterpret_cast<const char* (*)(size_t)>(sym("ZSTD_getErrorName"));
    a.release = reinterpret_cast<size_t (*)(void*)>(sym("ZSTD_freeDStream"));
    return a;
  }();
  return api;
}

inline std::string find_blob(const std::string& dir) {
  std::vector<std::string> found;
  if (DIR* d = opendir(dir.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 8 && n.compare(n.size() - 8, 8, ".bin.zst") == 0) {
        found.push_back(n);
      }
    }
    closedir(d);
  }
  if (found.size() != 1) {
    throw std::runtime_error(dir + " holds " + (found.empty() ? "no *.bin.zst" : "more than one *.bin.zst"));
  }
  return dir + "/" + found[0];
}

inline std::vector<std::string> blob_shards(const std::string& blob) {
  std::string dir = blob + ".raw";
  auto listed = [&]() {
    std::vector<std::string> out;
    std::ifstream done(dir + "/done");
    std::string f;
    while (done >> f) out.push_back(dir + "/" + f);
    return out;
  };
  if (auto have = listed(); !have.empty()) return have;

  const ZstdApi& z = zstd_api(blob);
  FILE* in = std::fopen(blob.c_str(), "rb");
  if (!in) throw std::runtime_error("Cannot open " + blob);

  std::string tmp = dir + ".part." + std::to_string(getpid());
  mkdir(tmp.c_str(), 0755);

  const size_t kShard = static_cast<size_t>(256) << 20;
  std::vector<char> pending;
  std::vector<std::string> names;
  FILE* out = nullptr;
  size_t in_shard = 0;

  auto emit = [&](bool all) {
    size_t at = 0;
    for (;;) {
      if (pending.size() - at < 20) break;
      int32_t h[5];
      std::memcpy(h, pending.data() + at, 20);
      size_t len = 20 + static_cast<size_t>(h[0]) + static_cast<size_t>(h[1]) +
                   static_cast<size_t>(h[2]) + 4 * static_cast<size_t>(h[3]) +
                   static_cast<size_t>(static_cast<uint32_t>(h[4]));
      if (pending.size() - at < len) break;
      std::string nm(pending.data() + at + 20 + h[0], static_cast<size_t>(h[1]));
      bool is_scale = nm.size() > 9 && nm.compare(nm.size() - 9, 9, "__q_scale") == 0;
      if (!out || (in_shard > 0 && in_shard + len > kShard && !is_scale)) {
        if (out) std::fclose(out);
        char file[16];
        std::snprintf(file, sizeof(file), "%03zu", names.size());
        names.push_back(file);
        out = std::fopen((tmp + "/" + file).c_str(), "wb");
        in_shard = 0;
        if (!out) throw std::runtime_error("Cannot write shard " + tmp + "/" + file);
      }
      if (std::fwrite(pending.data() + at, 1, len, out) != len) {
        std::fclose(out);
        throw std::runtime_error("Short write on shard");
      }
      in_shard += len;
      at += len;
    }
    pending.erase(pending.begin(), pending.begin() + static_cast<ptrdiff_t>(at));
    if (all && !pending.empty()) throw std::runtime_error(blob + ": truncated record");
  };

  void* ds = z.create();
  z.init(ds);
  std::vector<char> ib(1 << 20), ob(1 << 22);
  size_t got = 0;
  size_t last = 0;
  auto take = [&](ZIn& zi) {
    ZOut zo{ob.data(), ob.size(), 0};
    last = z.step(ds, &zo, &zi);
    if (z.isError(last)) {
      std::string err = z.errName(last);
      z.release(ds);
      std::fclose(in);
      if (out) std::fclose(out);
      throw std::runtime_error(blob + ": zstd error: " + err);
    }
    pending.insert(pending.end(), ob.data(), ob.data() + zo.pos);
    if (pending.size() > (static_cast<size_t>(64) << 20)) emit(false);
    return zo.pos;
  };
  while ((got = std::fread(ib.data(), 1, ib.size(), in)) > 0) {
    ZIn zi{ib.data(), got, 0};
    while (zi.pos < zi.size) take(zi);
  }
  while (last != 0) {
    ZIn zi{nullptr, 0, 0};
    if (take(zi) == 0) break;
  }
  z.release(ds);
  std::fclose(in);
  if (last != 0) {
    if (out) std::fclose(out);
    throw std::runtime_error(blob + ": truncated zstd stream");
  }
  emit(true);
  if (out) std::fclose(out);
  {
    std::ofstream done(tmp + "/done");
    for (const auto& n : names) done << n << "\n";
  }
  if (rename(tmp.c_str(), dir.c_str()) != 0) {
    if (auto have = listed(); !have.empty()) return have;
    throw std::runtime_error("Cannot rename " + tmp + " -> " + dir);
  }
  return listed();
}

struct RawSource {
  std::string file;
  std::vector<long long> shape;
  size_t n = 0;
  size_t src_off = 0;
  size_t scale_off = 0;
  size_t rows = 0;
  uint32_t kind = 0;   // 0=f32, 1=f16, 6=int8+scale, 7=bf16
  uint32_t bits = 1;
  uint32_t block = 1;
};

inline float f16_bits_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t frac = h & 0x03ffu;
  uint32_t f_bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      f_bits = sign;
    } else {
      exp = 1;
      while ((frac & 0x0400u) == 0) {
        frac <<= 1;
        --exp;
      }
      frac &= 0x03ffu;
      f_bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7f800000u | (frac << 13);
  } else {
    f_bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &f_bits, 4);
  return f;
}

inline float bf16_bits_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float load_f32_unaligned(const uint8_t* p) {
  uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t load_u16_unaligned(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void decode_slice_f32(const uint8_t* raw, const RawSource& s, size_t first, size_t count, float* dst) {
  if (s.kind == 0) {
    const uint8_t* base = raw + s.src_off + first * 4;
    if ((reinterpret_cast<uintptr_t>(base) & 3) == 0) {
      std::memcpy(dst, base, count * 4);
    } else {
      for (size_t o = 0; o < count; ++o) dst[o] = load_f32_unaligned(base + o * 4);
    }
  } else if (s.kind == 1) {
    const uint8_t* base = raw + s.src_off + first * 2;
    for (size_t o = 0; o < count; ++o) dst[o] = f16_bits_to_f32(load_u16_unaligned(base + o * 2));
  } else if (s.kind == 7) {
    const uint8_t* base = raw + s.src_off + first * 2;
    for (size_t o = 0; o < count; ++o) dst[o] = bf16_bits_to_f32(load_u16_unaligned(base + o * 2));
  } else if (s.kind == 6) {
    const uint8_t* qbase = raw + s.src_off;
    const uint8_t* sbase = raw + s.scale_off;
    const size_t blk = s.block;
    const size_t g = (s.rows + s.bits - 1) / s.bits;
    for (size_t o = 0; o < count; ++o) {
      const size_t i = first + o;
      const size_t row = i / blk;
      const size_t col = i - row * blk;
      const size_t sidx = (row / g) * blk + col;
      const float sc = load_f32_unaligned(sbase + sidx * 4);
      dst[o] = static_cast<float>(static_cast<int8_t>(qbase[i])) * sc;
    }
  } else {
    throw std::runtime_error("Unsupported decode kind " + std::to_string(s.kind));
  }
}

struct BundleTensor {
  HipSlice slice_f32;
  HipSlice slice_f16;
  size_t length = 0;
  std::vector<int64_t> shape;
  bool is_int = false;
};

class Af3HipBundle {
 public:
  HipBuffer slab_f32;
  HipBuffer slab_f16;
  std::unordered_map<std::string, BundleTensor> tensors;
  std::unordered_map<std::string, double> meta;

  void clear() {
    tensors.clear();
    meta.clear();
    slab_f32.release();
    slab_f16.release();
  }

  bool has(const std::string& name) const {
    return tensors.count(name) != 0 || meta.count(name) != 0;
  }

  bool has_tensor(const std::string& name) const {
    return tensors.count(name) != 0;
  }

  double get_meta(const std::string& name, double def = 0.0) const {
    auto it = meta.find(name);
    return (it != meta.end()) ? it->second : def;
  }

  double req_meta(const std::string& name) const {
    auto it = meta.find(name);
    if (it == meta.end()) throw std::runtime_error("Af3HipBundle: missing metadata " + name);
    return it->second;
  }

  bool flag(const std::string& name) const {
    auto it = meta.find(name);
    return it != meta.end() && it->second != 0.0;
  }

  const BundleTensor& at(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("Af3HipBundle: missing tensor " + name);
    return it->second;
  }

  void load(const std::string& bundle_dir, const std::string& family, hipStream_t stream = nullptr) {
    clear();

    const std::string blob = find_blob(bundle_dir);
    const std::vector<std::string> shards = blob_shards(blob);

    struct Rec {
      std::string dtype;
      std::vector<long long> shape;
      size_t offset = 0;
      size_t bytes = 0;
      std::string file;
    };
    std::map<std::string, Rec> recs;
    int32_t convention = 0;

    for (const std::string& shard : shards) {
      FILE* f = std::fopen(shard.c_str(), "rb");
      if (!f) throw std::runtime_error("Cannot open shard " + shard);
      size_t at_pos = 0;
      for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        std::string scope(static_cast<size_t>(h[0]), '\0');
        std::string name(static_cast<size_t>(h[1]), '\0');
        std::string dtype(static_cast<size_t>(h[2]), '\0');
        std::vector<int32_t> shape(static_cast<size_t>(h[3]));
        if (std::fread(scope.data(), 1, static_cast<size_t>(h[0]), f) != static_cast<size_t>(h[0]) ||
            std::fread(name.data(), 1, static_cast<size_t>(h[1]), f) != static_cast<size_t>(h[1]) ||
            std::fread(dtype.data(), 1, static_cast<size_t>(h[2]), f) != static_cast<size_t>(h[2]) ||
            std::fread(shape.data(), 4, static_cast<size_t>(h[3]), f) != static_cast<size_t>(h[3])) {
          std::fclose(f);
          throw std::runtime_error("Truncated record in shard " + shard);
        }
        at_pos += 20 + static_cast<size_t>(h[0]) + static_cast<size_t>(h[1]) +
                  static_cast<size_t>(h[2]) + 4 * static_cast<size_t>(h[3]);
        const size_t nbytes = static_cast<size_t>(static_cast<uint32_t>(h[4]));
        recs[scope + "/" + name] = Rec{
            dtype,
            std::vector<long long>(shape.begin(), shape.end()),
            at_pos,
            nbytes,
            shard};
        if (scope == "__meta__" && name == "__convention__" && dtype == "int32" && nbytes == 4) {
          int32_t v = 0;
          if (std::fread(&v, 4, 1, f) == 1) convention = v;
        }
        at_pos += nbytes;
        std::fseek(f, static_cast<long>(at_pos), SEEK_SET);
      }
      std::fclose(f);
    }

    std::map<std::string, RawSource> src;
    std::map<std::string, std::vector<long long>> shapes;
    for (const auto& kv : recs) {
      const std::string& nm = kv.first;
      const Rec& r = kv.second;
      if (nm.compare(0, 9, "__meta__/") == 0) continue;
      if (nm.size() > 9 && nm.compare(nm.size() - 9, 9, "__q_scale") == 0) continue;
      RawSource x{};
      x.file = r.file;
      x.shape = r.shape;
      x.n = 1;
      for (long long d : r.shape) x.n *= static_cast<size_t>(d);
      x.src_off = r.offset;
      if (r.dtype == "float32") {
        x.kind = 0;
      } else if (r.dtype == "float16") {
        x.kind = 1;
      } else if (r.dtype == "uint16") {
        x.kind = 7;
      } else if (r.dtype == "int8") {
        auto sc = recs.find(nm + "__q_scale");
        if (sc == recs.end() || sc->second.dtype != "float32" || r.shape.empty() || sc->second.file != r.file) {
          throw std::runtime_error(nm + ": int8 missing float32 __q_scale");
        }
        const auto& ss = sc->second.shape;
        if (ss.back() != r.shape.back() || (ss.size() != 1 && ss.size() != 2)) {
          throw std::runtime_error(nm + ": unsupported __q_scale layout");
        }
        x.kind = 6;
        x.scale_off = sc->second.offset;
        x.block = static_cast<uint32_t>(r.shape.back());
        x.rows = x.n / x.block;
        x.bits = (ss.size() == 1) ? 1u : static_cast<uint32_t>(ss[0]);
      } else {
        throw std::runtime_error(nm + ": unsupported dtype " + r.dtype);
      }
      src[nm] = x;
      shapes[nm] = r.shape;
    }
    if (convention >= 3) shapes["__meta__/__convention__"] = {1};

    lf::weights::Shapes S;
    S.shape = shapes;
    const std::vector<std::string> lines = lf::weights::af3WeightLines(family, S);

    struct Part {
      char op = 0;
      int rank = 0;
      int64_t dims[6]{};
      int64_t ds[6]{};
      int64_t s[2][6]{};
      int64_t dst = 0;
      int64_t off[2]{};
      std::string from[2];
    };
    struct Target {
      std::string name;
      size_t n = 0;
      char kind = 0;
      std::string from;
      size_t first = 0;
      std::vector<float> consts;
      std::vector<Part> parts;
      bool is_int = false;
      size_t byte_off = 0;
    };

    std::vector<Target> targets;
    std::unordered_map<std::string, size_t> target_of;
    auto get_target = [&](const std::string& name, size_t n) -> Target& {
      auto it = target_of.find(name);
      if (it != target_of.end()) {
        if (targets[it->second].n != n) {
          throw std::runtime_error("Weight walk length conflict for " + name);
        }
        return targets[it->second];
      }
      target_of[name] = targets.size();
      targets.push_back(Target{});
      targets.back().name = name;
      targets.back().n = n;
      return targets.back();
    };

    auto want_target = [](const std::string& name) {
      return name.compare(0, 6, "trunk.") == 0 ||
             name.compare(0, 11, "targetFeat.") == 0 ||
             name.compare(0, 11, "confidence.") == 0;
    };

    for (const std::string& line : lines) {
      std::istringstream in(line);
      char kind = 0;
      std::string name;
      in >> kind >> name;
      if (kind == 'm') {
        double v = 0.0;
        in >> v;
        meta[name] = v;
        continue;
      }
      if (!want_target(name)) continue;

      if (kind == 'b') {
        std::string from;
        size_t first = 0, n = 0;
        in >> from >> first >> n;
        auto it = src.find(from);
        if (it == src.end() || first + n > it->second.n) {
          throw std::runtime_error("Weight walk out-of-range slice on " + from);
        }
        Target& t = get_target(name, n);
        t.kind = 'b';
        t.from = from;
        t.first = first;
      } else if (kind == 'z') {
        size_t n = 0;
        in >> n;
        get_target(name, n).kind = 'z';
      } else if (kind == 'c') {
        size_t n = 0;
        in >> n;
        Target& t = get_target(name, n);
        t.kind = 'c';
        t.consts.resize(n);
        for (size_t k = 0; k < n; ++k) in >> t.consts[k];
      } else if (kind == 'I') {
        size_t n = 0;
        in >> n;
        Target& t = get_target(name, n);
        t.kind = 'c';
        t.is_int = true;
        t.consts.resize(n);
        for (size_t k = 0; k < n; ++k) {
          int32_t v = 0;
          in >> v;
          std::memcpy(&t.consts[k], &v, 4);
        }
      } else if (kind == 'p') {
        size_t n = 0;
        Part p{};
        in >> n >> p.op >> p.rank;
        if (p.rank < 1 || p.rank > 6) throw std::runtime_error("Malformed p line for " + name);
        for (int k = 0; k < p.rank; ++k) in >> p.dims[k];
        in >> p.dst;
        for (int k = 0; k < p.rank; ++k) in >> p.ds[k];
        const int nsrc = (p.op == 'o') ? 0 : (p.op == 'x' ? 2 : 1);
        for (int q = 0; q < nsrc; ++q) {
          in >> p.from[q] >> p.off[q];
          for (int k = 0; k < p.rank; ++k) in >> p.s[q][k];
          if (!src.count(p.from[q])) {
            throw std::runtime_error("Weight walk missing source " + p.from[q]);
          }
        }
        Target& t = get_target(name, n);
        t.kind = 'p';
        t.parts.push_back(p);
        if (p.op == 'i') t.is_int = true;
      } else {
        throw std::runtime_error(std::string("Unknown weight walk op: ") + kind);
      }
    }

    size_t total_bytes = 0;
    for (auto& t : targets) {
      total_bytes = (total_bytes + 255ull) & ~255ull;
      t.byte_off = total_bytes;
      total_bytes += std::max<size_t>(t.n, 1) * sizeof(float);
    }
    total_bytes = std::max<size_t>(total_bytes, 256);
    std::vector<uint8_t> host_f32(total_bytes, 0);
    uint8_t* base_ptr = host_f32.data();

    struct MappedFile {
      int fd = -1;
      void* ptr = nullptr;
      size_t size = 0;
      ~MappedFile() {
        if (ptr && ptr != MAP_FAILED) munmap(ptr, size);
        if (fd >= 0) close(fd);
      }
    };
    std::map<std::string, MappedFile> mapped;
    auto map_shard = [&](const std::string& path) -> const uint8_t* {
      auto it = mapped.find(path);
      if (it != mapped.end()) return reinterpret_cast<const uint8_t*>(it->second.ptr);
      MappedFile& mf = mapped[path];
      mf.fd = open(path.c_str(), O_RDONLY);
      if (mf.fd < 0) throw std::runtime_error("Cannot open shard " + path);
      struct stat st{};
      fstat(mf.fd, &st);
      mf.size = static_cast<size_t>(st.st_size);
      mf.ptr = mmap(nullptr, mf.size, PROT_READ, MAP_PRIVATE, mf.fd, 0);
      if (mf.ptr == MAP_FAILED) {
        mf.ptr = nullptr;
        throw std::runtime_error("Cannot mmap shard " + path);
      }
      return reinterpret_cast<const uint8_t*>(mf.ptr);
    };

    for (const auto& t : targets) {
      float* dst = reinterpret_cast<float*>(base_ptr + t.byte_off);
      if (t.kind == 'b') {
        const RawSource& rs = src.at(t.from);
        const uint8_t* raw = map_shard(rs.file);
        decode_slice_f32(raw, rs, t.first, t.n, dst);
      } else if (t.kind == 'c') {
        std::memcpy(dst, t.consts.data(), t.n * sizeof(float));
      }
    }

    std::unordered_map<std::string, std::vector<float>> decoded_part_src;
    auto get_part_src = [&](const std::string& nm) -> const float* {
      auto it = decoded_part_src.find(nm);
      if (it != decoded_part_src.end()) return it->second.data();
      const RawSource& rs = src.at(nm);
      std::vector<float>& buf = decoded_part_src[nm];
      buf.resize(rs.n);
      decode_slice_f32(map_shard(rs.file), rs, 0, rs.n, buf.data());
      return buf.data();
    };

    for (const auto& t : targets) {
      if (t.kind != 'p') continue;
      float* dst_base = reinterpret_cast<float*>(base_ptr + t.byte_off);
      for (const auto& p : t.parts) {
        const float* s0 = p.from[0].empty() ? nullptr : get_part_src(p.from[0]) + p.off[0];
        const float* s1 = p.from[1].empty() ? nullptr : get_part_src(p.from[1]) + p.off[1];
        float* dst = dst_base + p.dst;
        size_t total = 1;
        for (int k = 0; k < p.rank; ++k) total *= static_cast<size_t>(p.dims[k]);
        for (size_t o = 0; o < total; ++o) {
          size_t rem = o;
          int64_t d_off = 0, x_off = 0, y_off = 0;
          for (int k = p.rank - 1; k >= 0; --k) {
            const size_t dk = static_cast<size_t>(p.dims[k]);
            const int64_t idx = static_cast<int64_t>(rem % dk);
            rem /= dk;
            d_off += idx * p.ds[k];
            x_off += idx * p.s[0][k];
            y_off += idx * p.s[1][k];
          }
          float v = 0.0f;
          if (p.op == 'o') {
            v = 1.0f;
          } else if (p.op == 'x') {
            v = s0[x_off] * s1[y_off];
          } else if (p.op == 'i') {
            int32_t iv = static_cast<int32_t>(s0[x_off]);
            std::memcpy(&v, &iv, 4);
          } else {
            v = s0[x_off];
          }
          dst[d_off] = v;
        }
      }
    }

    // Upload FP32 slab to GPU
    slab_f32.allocate(total_bytes);
    if (stream) {
      HIP_CHECK(hipMemcpyAsync(slab_f32.d_ptr, host_f32.data(), total_bytes, hipMemcpyHostToDevice, stream));
    } else {
      HIP_CHECK(hipMemcpy(slab_f32.d_ptr, host_f32.data(), total_bytes, hipMemcpyHostToDevice));
    }

    // Build FP16 shadow slab on host (clamped to [-65504, 65504]) and upload once
    size_t f16_bytes = 0;
    std::vector<std::pair<size_t, size_t>> f16_offs;
    f16_offs.resize(targets.size(), {0, 0});
    for (size_t idx = 0; idx < targets.size(); ++idx) {
      if (targets[idx].is_int) continue;
      f16_bytes = (f16_bytes + 255ull) & ~255ull;
      size_t sz = std::max<size_t>(targets[idx].n, 1) * sizeof(__half);
      f16_offs[idx] = {f16_bytes, sz};
      f16_bytes += sz;
    }
    f16_bytes = std::max<size_t>(f16_bytes, 256);
    std::vector<uint8_t> host_f16(f16_bytes, 0);
    for (size_t idx = 0; idx < targets.size(); ++idx) {
      const auto& t = targets[idx];
      if (t.is_int) continue;
      const float* src_f = reinterpret_cast<const float*>(base_ptr + t.byte_off);
      auto* dst_h = reinterpret_cast<__half*>(host_f16.data() + f16_offs[idx].first);
      for (size_t i = 0; i < t.n; ++i) {
        float v = src_f[i];
        if (v > 65504.0f) v = 65504.0f;
        else if (v < -65504.0f) v = -65504.0f;
        dst_h[i] = __float2half(v);
      }
    }
    slab_f16.allocate(f16_bytes);
    if (stream) {
      HIP_CHECK(hipMemcpyAsync(slab_f16.d_ptr, host_f16.data(), f16_bytes, hipMemcpyHostToDevice, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
    } else {
      HIP_CHECK(hipMemcpy(slab_f16.d_ptr, host_f16.data(), f16_bytes, hipMemcpyHostToDevice));
    }

    auto* d_base32 = reinterpret_cast<uint8_t*>(slab_f32.d_ptr);
    auto* d_base16 = reinterpret_cast<uint8_t*>(slab_f16.d_ptr);
    for (size_t idx = 0; idx < targets.size(); ++idx) {
      const auto& t = targets[idx];
      BundleTensor bt{};
      bt.length = t.n;
      bt.is_int = t.is_int;
      bt.slice_f32 = HipSlice{d_base32 + t.byte_off, std::max<size_t>(t.n, 1) * sizeof(float)};
      if (!t.is_int) {
        bt.slice_f16 = HipSlice{d_base16 + f16_offs[idx].first, f16_offs[idx].second};
      }
      auto r_it = meta.find(t.name + "#r");
      if (r_it != meta.end()) {
        const int rank = static_cast<int>(r_it->second);
        for (int k = 0; k < rank; ++k) {
          bt.shape.push_back(static_cast<int64_t>(get_meta(t.name + "#" + std::to_string(k), 1.0)));
        }
      } else {
        bt.shape = {static_cast<int64_t>(t.n)};
      }
      tensors[t.name] = std::move(bt);
    }
  }
};

}  // namespace rocm_bundle
}  // namespace mosaic
}  // namespace vprot
