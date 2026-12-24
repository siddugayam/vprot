"""C++20 unit tests for shared headers under `csrc/common/` (`serve_ipc.hpp`, `cudw_reader.hpp`, `pdb_quiver.hpp`)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = REPO_ROOT / "csrc" / "common"

_CPP_HARNESS = r"""
#include "serve_ipc.hpp"
#include "cudw_reader.hpp"
#include "pdb_quiver.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

template <typename Fn>
bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_i64(std::ofstream& f, int64_t v)  { f.write(reinterpret_cast<const char*>(&v), 8); }

void test_serve_ipc_surrogates() {
    // Python json.dumps({"id": "req-\U0001f9ec-\u03b1"}, ensure_ascii=True)
    const std::string line = R"({"id":"req-\ud83e\uddec-\u03b1","note":"helix-\uD83D\uDE80"})";
    auto v = vprot::serve::parse_json(line);
    const std::string expected_id = "req-\xF0\x9F\xA7\xAC-\xCE\xB1";
    const std::string expected_note = "helix-\xF0\x9F\x9A\x80";
    assert(v.get_id_string("id") == expected_id);
    assert(v.get_string("note") == expected_note);

    // Round-trip through json_escape -> parse_json preserves valid UTF-8 bytes
    const std::string escaped = "{\"id\":" + vprot::serve::json_escape(v.get_id_string("id")) + "}";
    auto rt = vprot::serve::parse_json(escaped);
    assert(rt.get_id_string("id") == expected_id);

    // Reject unpaired high surrogate, high+non-low surrogate, lone low surrogate, and NUL
    assert(throws_runtime_error([] { vprot::serve::parse_json(R"({"x":"\ud83e"})"); }));
    assert(throws_runtime_error([] { vprot::serve::parse_json(R"({"x":"\ud83eX"})"); }));
    assert(throws_runtime_error([] { vprot::serve::parse_json(R"({"x":"\ud83e\u0041"})"); }));
    assert(throws_runtime_error([] { vprot::serve::parse_json(R"({"x":"\uddec"})"); }));
    assert(throws_runtime_error([] { vprot::serve::parse_json(R"({"x":"\u0000"})"); }));
}

void write_single_tensor_cudw(const std::string& path,
                              const std::vector<int64_t>& shape,
                              uint32_t dtype,
                              uint64_t nbytes,
                              uint64_t payload_bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write("CUDW", 4);
    write_u32(out, 1);  // version
    write_u32(out, 1);  // num_tensors
    write_u32(out, 0);  // reserved
    const std::string name = "w";
    write_u32(out, static_cast<uint32_t>(name.size()));
    out.write(name.data(), static_cast<std::streamsize>(name.size()));
    write_u32(out, static_cast<uint32_t>(shape.size()));
    for (int64_t d : shape) write_i64(out, d);
    write_u32(out, dtype);
    write_u64(out, 0);  // offset
    write_u64(out, nbytes);
    uint64_t data_off = static_cast<uint64_t>(out.tellp()) + 8;
    write_u64(out, data_off);
    std::vector<char> slab(payload_bytes, 0);
    if (!slab.empty()) out.write(slab.data(), static_cast<std::streamsize>(slab.size()));
}

void test_cudw_reader_bounds(const std::string& tmp_dir) {
    // 1. Valid f32 [2, 3] tensor (24 bytes)
    {
        std::string p = tmp_dir + "/valid.cudw";
        write_single_tensor_cudw(p, {2, 3}, 0, 24, 24);
        std::ifstream f(p, std::ios::binary);
        auto m = vprot::parse_cudw_stream(f, p);
        assert(m.tensors.size() == 1);
        assert(m.tensors[0].numel() == 6);
        assert(m.slab_bytes == 24);
    }
    // 2. Negative dimension rejected (even after a zero dim)
    {
        vprot::CudwTensorMeta meta;
        meta.shape = {0, -5};
        assert(throws_runtime_error([&] { (void)meta.numel(); }));
    }
    // 3. Signed int64 overflow in numel() rejected
    {
        vprot::CudwTensorMeta meta;
        meta.shape = {1LL << 32, 1LL << 32};
        assert(throws_runtime_error([&] { (void)meta.numel(); }));
    }
    // 4. Unknown dtype code rejected
    {
        std::string p = tmp_dir + "/bad_dtype.cudw";
        write_single_tensor_cudw(p, {2, 2}, 99, 16, 16);
        std::ifstream f(p, std::ios::binary);
        assert(throws_runtime_error([&] { (void)vprot::parse_cudw_stream(f, p); }));
    }
    // 5. Payload smaller than shape * dtype_bytes rejected
    {
        std::string p = tmp_dir + "/short_payload.cudw";
        write_single_tensor_cudw(p, {16, 16}, 0 /*f32 => 1024B*/, 16, 16);
        std::ifstream f(p, std::ios::binary);
        assert(throws_runtime_error([&] { (void)vprot::parse_cudw_stream(f, p); }));
    }
}

void test_pdb_quiver_crlf_and_column_widths(const std::string& tmp_dir) {
    // 1. CRLF Quiver + REMARK PDBinfo-LABEL round-trip
    std::string qv_path = tmp_dir + "/crlf.qv";
    {
        std::ofstream f(qv_path, std::ios::binary);
        f << "QV_TAG design_0\r\n"
          << "QV_SCORE design_0 plddt=0.91|pae=3.2\r\n"
          << "ATOM      1  N   ALA H   1       1.000   2.000   3.000  1.00  0.00\r\n"
          << "ATOM      2  CA  ALA H   1       1.500   2.500   3.500  1.00  0.00\r\n"
          << "ATOM      3  C   ALA H   1       2.000   3.000   4.000  1.00  0.00\r\n"
          << "ATOM      4  O   ALA H   1       2.500   3.500   4.500  1.00  0.00\r\n"
          << "REMARK PDBinfo-LABEL:    1 H3\r\n"
          << "TER\r\n";
    }
    auto recs = vprot::read_quiver(qv_path);
    assert(recs.size() == 1);
    assert(recs[0].tag == "design_0");
    assert(recs[0].score_str == "plddt=0.91|pae=3.2");
    auto pose = vprot::parse_hlt_pdblines(recs[0].pdblines, recs[0].tag);
    assert(pose.length() == 1);
    assert(pose.cdr_dict["H3"].size() == 1 && pose.cdr_dict["H3"][0] == 1);
    assert(std::abs(pose.xyz[0][1][0] - 1.5f) < 1e-4f);

    // 2. Large pose (> 25,000 residues => > 100,000 atoms and > 9,999 residue index) keeps x/y/z in columns 31..54
    vprot::BackbonePose big;
    const int n_res = 25005;
    big.seq_mpnn.assign(n_res, 0);
    big.chain.assign(n_res, 'A');
    big.resnum.resize(n_res);
    big.xyz.resize(n_res);
    for (int i = 0; i < n_res; ++i) {
        big.resnum[i] = i + 1;
        for (int a = 0; a < 4; ++a) {
            big.xyz[i][a] = {12.345f, -67.890f, 100.250f};
        }
    }
    auto out_lines = vprot::pose_to_pdblines(big);
    // Check last ATOM line before TER (atom #100,020, residue #25,005)
    const std::string& last_atom = out_lines[out_lines.size() - 2];
    assert(last_atom.compare(0, 4, "ATOM") == 0);
    assert(last_atom.size() == 67);  // exact fixed-width PDB line length including '\n'
    assert(std::abs(std::stof(last_atom.substr(30, 8)) - 12.345f) < 1e-3f);
    assert(std::abs(std::stof(last_atom.substr(38, 8)) - (-67.890f)) < 1e-3f);
    assert(std::abs(std::stof(last_atom.substr(46, 8)) - 100.250f) < 1e-3f);
}

}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2);
    std::string tmp_dir = argv[1];
    test_serve_ipc_surrogates();
    test_cudw_reader_bounds(tmp_dir);
    test_pdb_quiver_crlf_and_column_widths(tmp_dir);
    std::cout << "csrc/common C++20 header suite: ALL PASSED\n";
    return 0;
}
"""


def _find_cxx_compiler() -> str | None:
    for cand in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if cand and shutil.which(cand):
            return cand
    return None


def test_common_cpp20_headers(tmp_path: Path) -> None:
    cxx = _find_cxx_compiler()
    if cxx is None:
        pytest.skip("No C++20 compiler found on PATH")

    src = tmp_path / "test_common_headers.cpp"
    exe = tmp_path / "test_common_headers"
    src.write_text(_CPP_HARNESS)

    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").is_dir():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")

    comp = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", f"-I{COMMON_DIR}", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert comp.returncode == 0, f"Compilation failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

    run = subprocess.run([str(exe), str(tmp_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Harness failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert "ALL PASSED" in run.stdout
