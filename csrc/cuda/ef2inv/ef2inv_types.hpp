#pragma once

#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace vprot::ef2inv {

// Standard ESMFold2 folding-trunk 20-AA order (TOKENS[2:22]: ALA..VAL).
static constexpr const char* FT_AA_20 = "ARNDCQEGHILKMFPSTWYV";
// ESMC LM token order at vocab positions 4..23.
static constexpr const char* ESM_AA_20 = "LAGVSERTIDPKQNFYMHWC";

static constexpr int FT_AA_OFFSET = 2;       // <pad>=0, -=1, ALA=2..VAL=21, UNK=22, total 33
static constexpr int FT_NUM_RES_TYPES = 33;
static constexpr int ESM_AA_OFFSET = 4;      // <cls>=0, <pad>=1, <eos>=2, <unk>=3, L=4..C=23
static constexpr int ESM_CLS_ID = 0;
static constexpr int ESM_PAD_ID = 1;
static constexpr int ESM_EOS_ID = 2;
static constexpr int ESM_UNK_ID = 3;
static constexpr int ESM_MASK_ID = 32;
static constexpr int FT_CYS_IDX = 4;         // C in ARNDCQEGHILKMFPSTWYV

// Maps folding-trunk AA index (0..19) -> ESMC AA offset (0..19, where vocab id = 4 + offset).
// Verified against _folding_trunk_to_lm_aa_vocab_matrix in Biohub binder_design.py:
// A->1, R->6, N->13, D->9, C->19, Q->12, E->5, G->2, H->17, I->8,
// L->0, K->11, M->16, F->14, P->10, S->4, T->7, W->18, Y->15, V->3.
static constexpr int FT_TO_LM_AA[20] = {
    1, 6, 13, 9, 19, 12, 5, 2, 17, 8, 0, 11, 16, 14, 10, 4, 7, 18, 15, 3
};

// Inverse permutation: ESMC AA offset (0..19) -> folding-trunk AA index (0..19).
static constexpr int LM_TO_FT_AA[20] = {
    10, 0, 7, 19, 15, 6, 1, 16, 9, 3, 14, 11, 5, 2, 13, 18, 12, 8, 17, 4
};

inline int aa_to_ft_idx(char aa) {
    for (int i = 0; i < 20; ++i) {
        if (FT_AA_20[i] == aa) return i;
    }
    return -1;
}

inline int aa_to_esm_id(char aa) {
    int fi = aa_to_ft_idx(aa);
    return fi >= 0 ? (ESM_AA_OFFSET + FT_TO_LM_AA[fi]) : ESM_UNK_ID;
}

inline std::string resolve_target_sequence(const std::string& name_or_seq) {
    static const std::map<std::string, std::string> presets = {
        {"cd45",
         "GSPGEPQIIFCRSEAAHQGVITWNPPQRSFHNFTLCYIKETEKDCLNLDKNLIKYDLQNLKPYTKYVLSLHAYIIAKVQRNGSAAMCHFTTKSAPPSQVWNMTVSMTSDNSMHVKCRPPRDRNGPHERYHLEVEAGNTLVRNESHKNCDFRVKDLQYSTDYTFKAYFHNGDYPGEPFILHHSTSY"},
        {"ctla4",
         "MHVAQPAVVLASSRGIASFVCEYASPGKATEVRVTVLRQADSQVTEVCAATYMMGNELTFLDDSICTGTSSGNQVNLTIQGLRAMDTGLYICKVELMYPPPYYLGIGNGTQIYVIDPE"},
        {"egfr",
         "RKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCV"},
        {"pd-l1",
         "AFTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNA"},
        {"pdgfr",
         "GFLPNDAEELFIFLTEITEITIPCRVTDPQLVVTLHEKKGDVALPVPYDHQRGFSGIFEDRSYICKTTIGDREVDSDAYYVYRLQVSSINVSVNAVQTVVRQGENITLMCIVIGNEVVNFEWTYPRKESGRLVEPVTDFLLDMPYHIRSILHIPSAELEDSGTYTCNVTESVNDHQDEKAINITVVE"},
    };
    auto it = presets.find(name_or_seq);
    if (it != presets.end()) return it->second;
    return name_or_seq;
}

// Build binder prompt string (`#` = mutable, AA letter = fixed) matching Biohub BINDER_PROMPT_FACTORIES.
inline std::pair<std::string, bool> build_binder_prompt(
    const std::string& prompt_name,
    int binder_len,
    uint64_t seed,
    const std::string& custom_binder_seq = "") {
    if (!custom_binder_seq.empty()) {
        bool has_fixed = false;
        for (char c : custom_binder_seq) {
            if (c != '#') { has_fixed = true; break; }
        }
        return {custom_binder_seq, has_fixed};
    }
    std::mt19937_64 rng(seed);
    auto randint = [&](int lo, int hi) -> int {
        std::uniform_int_distribution<int> dist(lo, hi);
        return dist(rng);
    };
    if (prompt_name.empty() || prompt_name == "minibinder") {
        int L = binder_len > 0 ? binder_len : randint(60, 200);
        return {std::string(L, '#'), false};
    }
    auto make_scfv = [&](const char* p0, const char* p1, const char* p2, const char* p3,
                         const char* p4, const char* p5, const char* p6,
                         int h3_lo, int h3_hi) -> std::string {
        int h1 = randint(7, 9), h2 = randint(5, 6), h3 = randint(h3_lo, h3_hi);
        int l1 = randint(11, 16), l2 = 7, l3 = 9;
        return std::string(p0) + std::string(h1, '#') + p1 + std::string(h2, '#') + p2 +
               std::string(h3, '#') + p3 + std::string(l1, '#') + p4 + std::string(l2, '#') +
               p5 + std::string(l3, '#') + p6;
    };
    if (prompt_name == "trastuzumab_framework_vhvl") {
        return {make_scfv(
            "EVQLVESGGGLVQPGGSLRLSCAAS",
            "YIHWVRQAPGKGLEWVARI",
            "TRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSR",
            "WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC",
            "WYQQKPGKAPKLLIY",
            "GVPSRFSGSRSGTDFTLTISSLQPEDFATYYC",
            "FGQGTKVEIK", 9, 15), true};
    }
    if (prompt_name == "atezolizumab_framework_vhvl") {
        return {make_scfv(
            "EVQLVESGGGLVQPGGSLRLSCAAS",
            "WIHWVRQAPGKGLEWVAWI",
            "TYYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCAR",
            "WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC",
            "WYQQKPGKAPKLLIY",
            "GVPSRFSGSGSGTDFTLTISSLQPEDFATYYC",
            "FGQGTKVEIK", 9, 15), true};
    }
    if (prompt_name == "ocankitug_framework_vhvl") {
        return {make_scfv(
            "QVQLVQSGAEVKKPGSSVKVSCKAS",
            "WMHWVRQAPGQGLEWMGII",
            "TSLNQKFQGRVTITADTSTSTAYMELSSLRSEDTAVYYCAR",
            "WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC",
            "WYQQKPGKAPKLLIY",
            "GVPSRFSGSGSGTDFTLTISSLQPEDFATYYC",
            "FGQGTKVEIK", 8, 14), true};
    }
    throw std::runtime_error("Unknown binder prompt preset: " + prompt_name);
}

// Parse hotspot IDs like ["Y39", "M98"] (1-indexed within target_sequence) -> 0-indexed positions.
inline std::vector<int> parse_hotspots(const std::string& target_seq, const std::vector<std::string>& ids) {
    std::vector<int> out;
    int Lt = static_cast<int>(target_seq.size());
    for (const auto& id : ids) {
        if (id.empty()) continue;
        int pos1 = 0;
        char expected_aa = 0;
        if (id[0] >= 'A' && id[0] <= 'Z') {
            expected_aa = id[0];
            pos1 = std::stoi(id.substr(1));
        } else {
            pos1 = std::stoi(id);
        }
        if (pos1 < 1 || pos1 > Lt) {
            throw std::runtime_error("Hotspot out of range: " + id);
        }
        if (expected_aa && target_seq[pos1 - 1] != expected_aa) {
            throw std::runtime_error(
                "Hotspot residue mismatch for " + id + ": target has " +
                std::string(1, target_seq[pos1 - 1]));
        }
        out.push_back(pos1 - 1);
    }
    return out;
}

struct Ef2InvModelInfo {
    int esmc_layers = 0;
    int esmc_dim = 0;
    int esmc_heads = 0;
    int esmc_ffn = 0;
    int esmc_vocab = 64;
    int trunk_blocks = 0;
    int pair_dim = 256;
    int pair_factor = 4;
    int atom_blocks = 3;
    int atom_dim = 128;
    int atom_hidden = 256;
    int single_inputs = 451;
    int distogram_bins = 128;
    int shim_states = 0;
    bool has_alt_trunk = false;
    bool fast_mode = true;
};

struct Ef2InvLossWeights {
    float intra_contact = 0.5f;
    float inter_contact = 0.5f;
    float glob = 0.2f;
    float epitope = 0.5f;
    float epitope_contact_distance = 12.0f;
};

struct Ef2InvDesignParams {
    std::string target_sequence;
    std::string prompt = "minibinder";
    std::string binder_sequence;       // Optional explicit prompt with `#` at mutable positions
    int binder_len = 80;
    std::vector<std::string> hotspots;
    int steps = 150;
    int num_loops = 1;                 // ESMFold2 recycle loops during inversion (default 1 -> 2 passes)
    float learning_rate = 0.1f;
    float temperature_min = 0.01f;
    float plm_weight = -1.0f;          // <0 => auto: 0.05 if antibody else 0.15
    float lm_mask_fraction = 0.15f;
    int lm_mask_passes = 4;
    float lm_dropout = 0.5f;           // Inversion default = 0.5; set 0.0 for deterministic oracle checks
    uint64_t seed = 0;
    bool compat_drop_rope_grad = false; // Reproduce upstream EF2INV-0003 bug if true
    bool disallow_cys = true;
    std::string out_dir;               // Optional directory to write design PDB / summary
    std::string cf_ef2_bin;            // Optional cf-ef2 binary path for final hero critic refold
};

struct Ef2InvStepLosses {
    float intra_contact = 0.0f;
    float inter_contact = 0.0f;
    float glob = 0.0f;
    float epitope = 0.0f;
    float struct_total = 0.0f;
    float plm_loss = 0.0f;
    float total_loss = 0.0f;
    float temperature = 1.0f;
    float distogram_iptm_proxy = 0.0f;
};

struct Ef2InvDesignResult {
    std::string target_sequence;
    std::string best_binder_sequence;
    std::string best_complex_sequence; // target|binder
    float best_loss = 1e30f;
    float best_iptm_proxy = 0.0f;
    std::string pdb_path;
    std::vector<Ef2InvStepLosses> trajectory;
    std::vector<float> final_logits;   // [L_binder * 20]
    double elapsed_ms = 0.0;
};

}  // namespace vprot::ef2inv
