#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace vprot {

inline uint64_t cudw_dtype_elem_bytes(uint32_t dtype) {
    switch (dtype) {
        case 0: return 4;  // f32
        case 1: return 2;  // bf16
        case 2: return 2;  // f16
        case 3: return 4;  // i32
        case 4: return 8;  // i64
        default:
            throw std::runtime_error("Unsupported tensor dtype code in CUDW pack: " + std::to_string(dtype));
    }
}

// Backend-agnostic CUDW v1 binary weight pack reader.
// File format ("CUDW" v1):
//   [4B magic "CUDW"][u32 version=1][u32 num_tensors][u32 reserved=0]
//   Repeat num_tensors times:
//     [u32 name_len][name bytes][u32 ndim][i64 shape[ndim]]
//     [u32 dtype (0=f32,1=bf16,2=f16,3=i32,4=i64)][u64 offset_bytes][u64 nbytes]
//   [u64 data_offset]
//   [raw 16B-aligned data slab starting at data_offset]

struct CudwTensorMeta {
    std::string name;
    std::vector<int64_t> shape;
    uint32_t dtype = 0;  // 0=f32, 1=bf16, 2=f16, 3=i32, 4=i64
    uint64_t offset = 0;
    uint64_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) {
            if (s < 0) {
                throw std::runtime_error("Negative tensor dimension in CUDW pack");
            }
            if (s == 0) {
                n = 0;
                continue;
            }
            if (n > 0 && n > std::numeric_limits<int64_t>::max() / s) {
                throw std::runtime_error("Tensor element count overflow in CUDW pack");
            }
            n *= s;
        }
        return n;
    }
};

struct CudwManifest {
    uint64_t data_offset = 0;
    uint64_t slab_bytes = 0;
    std::vector<CudwTensorMeta> tensors;
};

inline CudwManifest parse_cudw_stream(std::ifstream& f, const std::string& path) {
    f.seekg(0, std::ios::end);
    std::streamoff file_size_off = f.tellg();
    if (file_size_off < 24) {
        throw std::runtime_error("Weight pack too small or unreadable: " + path);
    }
    uint64_t file_size = static_cast<uint64_t>(file_size_off);
    f.seekg(0, std::ios::beg);

    char magic[4];
    f.read(magic, 4);
    if (!f || std::string(magic, 4) != "CUDW") {
        throw std::runtime_error("Invalid weight pack magic in: " + path);
    }
    uint32_t version = 0, num_tensors = 0, reserved = 0;
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&num_tensors), 4);
    f.read(reinterpret_cast<char*>(&reserved), 4);
    if (!f || version != 1 || num_tensors > 1000000u) {
        throw std::runtime_error("Unsupported or invalid weight pack header in: " + path);
    }

    CudwManifest manifest;
    manifest.tensors.resize(num_tensors);
    uint64_t max_end = 0;
    for (uint32_t i = 0; i < num_tensors; ++i) {
        auto& entry = manifest.tensors[i];
        uint32_t name_len = 0;
        f.read(reinterpret_cast<char*>(&name_len), 4);
        if (!f || name_len > 4096u) {
            throw std::runtime_error("Invalid tensor name length in: " + path);
        }
        entry.name.resize(name_len);
        f.read(entry.name.data(), name_len);
        uint32_t ndim = 0;
        f.read(reinterpret_cast<char*>(&ndim), 4);
        if (!f || ndim > 16u) {
            throw std::runtime_error("Invalid tensor ndim in: " + path);
        }
        entry.shape.resize(ndim);
        if (ndim > 0) {
            f.read(reinterpret_cast<char*>(entry.shape.data()),
                   static_cast<std::streamsize>(static_cast<size_t>(ndim) * sizeof(int64_t)));
        }
        f.read(reinterpret_cast<char*>(&entry.dtype), 4);
        f.read(reinterpret_cast<char*>(&entry.offset), 8);
        f.read(reinterpret_cast<char*>(&entry.nbytes), 8);
        if (!f || entry.offset > file_size || entry.nbytes > file_size - entry.offset) {
            throw std::runtime_error("Tensor offset/size out of bounds in: " + path);
        }
        uint64_t elem_bytes = cudw_dtype_elem_bytes(entry.dtype);
        uint64_t numel_u = static_cast<uint64_t>(entry.numel());
        if (elem_bytes > 0 && numel_u > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            throw std::runtime_error("Tensor byte count overflow in: " + path);
        }
        if (entry.nbytes < numel_u * elem_bytes) {
            throw std::runtime_error("Tensor payload smaller than shape*dtype in: " + path);
        }
        uint64_t end = entry.offset + entry.nbytes;
        if (end > max_end) max_end = end;
    }

    uint64_t data_offset = 0;
    f.read(reinterpret_cast<char*>(&data_offset), 8);
    if (!f || max_end == 0 || data_offset > file_size || max_end > file_size - data_offset) {
        throw std::runtime_error("Invalid weight pack data slab bounds in: " + path);
    }
    manifest.data_offset = data_offset;
    manifest.slab_bytes = max_end;
    return manifest;
}

inline void read_cudw_slab_into(std::ifstream& f,
                                const CudwManifest& manifest,
                                void* dst_buf,
                                const std::string& path) {
    f.seekg(static_cast<std::streamoff>(manifest.data_offset), std::ios::beg);
    f.read(reinterpret_cast<char*>(dst_buf), static_cast<std::streamsize>(manifest.slab_bytes));
    if (!f) {
        throw std::runtime_error("Truncated weight pack data in: " + path);
    }
}

}  // namespace vprot
