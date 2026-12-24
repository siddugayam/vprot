#pragma once

#if defined(__CUDACC__) || defined(VPROT_CUDA_BACKEND)
#include <cuda_runtime.h>
#elif defined(__HIPCC__) || defined(VPROT_ROCM_BACKEND)
#include <hip/hip_runtime.h>
#endif
#include <csignal>

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vprot {
namespace serve {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool has(const std::string& k) const {
        return type == Type::Object && obj.find(k) != obj.end();
    }

    const JsonValue& at(const std::string& k) const {
        auto it = obj.find(k);
        if (type != Type::Object || it == obj.end()) {
            throw std::runtime_error("Missing required JSON key: " + k);
        }
        return it->second;
    }

    std::string get_string(const std::string& k, const std::string& def = "") const {
        if (!has(k)) return def;
        const auto& v = obj.at(k);
        if (v.is_null()) return def;
        if (!v.is_string()) throw std::runtime_error("JSON key '" + k + "' must be a string");
        return v.str;
    }

    // Correlation ID helper: accepts string or integer ID cleanly.
    std::string get_id_string(const std::string& k = "id") const {
        if (!has(k)) return "";
        const auto& v = obj.at(k);
        if (v.is_null()) return "";
        if (v.is_string()) return v.str;
        if (v.is_number() && std::isfinite(v.num)) {
            return std::to_string(static_cast<long long>(std::llround(v.num)));
        }
        throw std::runtime_error("JSON key '" + k + "' must be a string or number");
    }

    int get_int(const std::string& k, int def = 0) const {
        if (!has(k)) return def;
        const auto& v = obj.at(k);
        if (v.is_null()) return def;
        if (!v.is_number() || !std::isfinite(v.num)) {
            throw std::runtime_error("JSON key '" + k + "' must be a finite number");
        }
        double rounded = std::round(v.num);
        if (rounded < static_cast<double>(std::numeric_limits<int>::min()) ||
            rounded > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("JSON key '" + k + "' integer out of 32-bit range");
        }
        return static_cast<int>(rounded);
    }

    int64_t get_int64(const std::string& k, int64_t def = 0) const {
        if (!has(k)) return def;
        const auto& v = obj.at(k);
        if (v.is_null()) return def;
        if (!v.is_number() || !std::isfinite(v.num)) {
            throw std::runtime_error("JSON key '" + k + "' must be a finite number");
        }
        // 2^53 safe exact integer range in IEEE-754 double
        constexpr double kMaxSafe = 9007199254740992.0;
        if (v.num < -kMaxSafe || v.num > kMaxSafe) {
            throw std::runtime_error("JSON key '" + k + "' integer out of safe range");
        }
        return static_cast<int64_t>(std::llround(v.num));
    }

    double get_double(const std::string& k, double def = 0.0) const {
        if (!has(k)) return def;
        const auto& v = obj.at(k);
        if (v.is_null()) return def;
        if (!v.is_number() || !std::isfinite(v.num)) {
            throw std::runtime_error("JSON key '" + k + "' must be a finite number");
        }
        return v.num;
    }

    bool get_bool(const std::string& k, bool def = false) const {
        if (!has(k)) return def;
        const auto& v = obj.at(k);
        if (v.is_null()) return def;
        if (v.is_bool()) return v.b;
        if (v.is_number() && std::isfinite(v.num)) return v.num != 0.0;
        throw std::runtime_error("JSON key '" + k + "' must be a boolean");
    }
};

class JsonParser {
public:
    static constexpr int kMaxDepth = 64;

    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonValue parse() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON input");
        }
        return v;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected end of JSON input");
        return s_[pos_];
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeds limit (64)");
        }
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') return parse_string();
        if (c == 't') return parse_literal("true", true);
        if (c == 'f') return parse_literal("false", false);
        if (c == 'n') return parse_null();
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number();
        throw std::runtime_error(std::string("Unexpected JSON token: ") + c);
    }

    JsonValue parse_null() {
        if (s_.compare(pos_, 4, "null") != 0) throw std::runtime_error("Invalid JSON literal");
        pos_ += 4;
        return JsonValue{};
    }

    JsonValue parse_literal(const char* lit, bool val) {
        size_t len = std::char_traits<char>::length(lit);
        if (s_.compare(pos_, len, lit) != 0) throw std::runtime_error("Invalid JSON literal");
        pos_ += len;
        JsonValue v;
        v.type = JsonValue::Type::Bool;
        v.b = val;
        return v;
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            throw std::runtime_error("Malformed JSON number");
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("Leading zeros not allowed in JSON number");
            }
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("Malformed fractional JSON number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                throw std::runtime_error("Malformed exponent in JSON number");
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        double val = 0.0;
        try {
            val = std::stod(s_.substr(start, pos_ - start));
        } catch (const std::exception&) {
            throw std::runtime_error("JSON number out of range");
        }
        if (!std::isfinite(val)) {
            throw std::runtime_error("Non-finite JSON number");
        }
        JsonValue v;
        v.type = JsonValue::Type::Number;
        v.num = val;
        return v;
    }

    uint16_t parse_hex4() {
        if (pos_ + 4 > s_.size()) throw std::runtime_error("Invalid \\u escape");
        uint16_t code = 0;
        for (int k = 0; k < 4; ++k) {
            unsigned char hc = static_cast<unsigned char>(s_[pos_ + k]);
            if (!std::isxdigit(hc)) {
                throw std::runtime_error("Non-hex character in \\u escape");
            }
            code = static_cast<uint16_t>(code << 4);
            if (hc >= '0' && hc <= '9') code = static_cast<uint16_t>(code | (hc - '0'));
            else if (hc >= 'a' && hc <= 'f') code = static_cast<uint16_t>(code | (hc - 'a' + 10));
            else code = static_cast<uint16_t>(code | (hc - 'A' + 10));
        }
        pos_ += 4;
        return code;
    }

    JsonValue parse_string() {
        if (s_[pos_] != '"') throw std::runtime_error("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
            char c = static_cast<char>(uc);
            if (c == '"') {
                JsonValue v;
                v.type = JsonValue::Type::String;
                v.str = std::move(out);
                return v;
            }
            if (uc < 0x20) {
                throw std::runtime_error("Unescaped control character in JSON string");
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape in JSON string");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp == 0) {
                            throw std::runtime_error("NUL byte (\\u0000) not permitted in JSON string");
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                throw std::runtime_error("Unpaired high surrogate in JSON string");
                            }
                            pos_ += 2;
                            uint32_t low = parse_hex4();
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                throw std::runtime_error("Invalid low surrogate in JSON string");
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            throw std::runtime_error("Unpaired low surrogate in JSON string");
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else if (cp < 0x10000u) {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: throw std::runtime_error("Unknown JSON escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_array(int depth) {
        ++pos_;  // '['
        JsonValue v;
        v.type = JsonValue::Type::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr.push_back(parse_value(depth));
            skip_ws();
            char c = peek();
            if (c == ']') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            ++pos_;
        }
    }

    JsonValue parse_object(int depth) {
        ++pos_;  // '{'
        JsonValue v;
        v.type = JsonValue::Type::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            JsonValue key = parse_string();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("Expected ':' in JSON object");
            ++pos_;
            v.obj[key.str] = parse_value(depth);
            skip_ws();
            char c = peek();
            if (c == '}') {
                ++pos_;
                return v;
            }
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            ++pos_;
        }
    }

    const std::string& s_;
    size_t pos_ = 0;
};

inline JsonValue parse_json(const std::string& line) {
    return JsonParser(line).parse();
}

inline void init_serve_stdio() {
    std::signal(SIGPIPE, SIG_IGN);
}

// Read one newline-delimited JSON line up to max_bytes (prevents unbounded host RAM OOM).
// Returns false on EOF; sets overflow=true (and drains up to '\n') when a line exceeds max_bytes.
inline bool read_json_line(std::istream& is,
                           std::string& out,
                           bool& overflow,
                           size_t max_bytes = 64ULL << 20) {
    out.clear();
    overflow = false;
    int ch = 0;
    while ((ch = is.get()) != std::char_traits<char>::eof()) {
        if (ch == '\n') return true;
        if (!overflow) {
            if (out.size() < max_bytes) {
                out.push_back(static_cast<char>(ch));
            } else {
                overflow = true;
                out.clear();
            }
        }
    }
    return !out.empty() || overflow;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

inline void query_vram_mb(double& used_mb, double& free_mb, double& total_mb) {
#if defined(__CUDACC__) || defined(VPROT_CUDA_BACKEND)
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        constexpr double kMib = 1024.0 * 1024.0;
        free_mb = free_b / kMib;
        total_mb = total_b / kMib;
        used_mb = (total_b > free_b) ? ((total_b - free_b) / kMib) : 0.0;
    } else {
        used_mb = free_mb = total_mb = 0.0;
    }
#elif defined(__HIPCC__) || defined(VPROT_ROCM_BACKEND)
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        constexpr double kMib = 1024.0 * 1024.0;
        free_mb = free_b / kMib;
        total_mb = total_b / kMib;
        used_mb = (total_b > free_b) ? ((total_b - free_b) / kMib) : 0.0;
    } else {
        used_mb = free_mb = total_mb = 0.0;
    }
#elif defined(__APPLE__) && defined(VPROT_METAL_BACKEND)
    extern void vprot_metal_query_memory_bytes(size_t* free_bytes, size_t* total_bytes);
    size_t free_b = 0, total_b = 0;
    vprot_metal_query_memory_bytes(&free_b, &total_b);
    constexpr double kMib = 1024.0 * 1024.0;
    free_mb = free_b / kMib;
    total_mb = total_b / kMib;
    used_mb = (total_b > free_b) ? ((total_b - free_b) / kMib) : 0.0;
#else
    used_mb = free_mb = total_mb = 0.0;
#endif
}

inline bool emit_json_line(const std::string& json_line) {
    size_t written = std::fwrite(json_line.data(), 1, json_line.size(), stdout);
    int nl = std::fputc('\n', stdout);
    int fl = std::fflush(stdout);
    return (written == json_line.size()) && (nl != EOF) && (fl == 0) && !std::ferror(stdout);
}

inline std::string fmt_double(double v, int prec = 4) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

inline void emit_ready_banner(const std::string& model_name,
                              bool vmm_active,
                              double vmm_mapped_mb = 0.0,
                              const std::string& extra_fields = "") {
    init_serve_stdio();
    double used_mb = 0, free_mb = 0, total_mb = 0;
    query_vram_mb(used_mb, free_mb, total_mb);
    std::ostringstream oss;
    oss << "{\"event\":\"ready\",\"model\":" << json_escape(model_name)
        << ",\"vmm_active\":" << (vmm_active ? "true" : "false")
        << ",\"vmm_mapped_mb\":" << fmt_double(vmm_mapped_mb, 2)
        << ",\"vram_used_mb\":" << fmt_double(used_mb, 2)
        << ",\"vram_free_mb\":" << fmt_double(free_mb, 2)
        << ",\"vram_total_mb\":" << fmt_double(total_mb, 2);
    if (!extra_fields.empty()) oss << "," << extra_fields;
    oss << "}";
    emit_json_line(oss.str());
}

inline bool emit_error_reply(const std::string& req_id, const std::string& err_msg) {
    std::ostringstream oss;
    oss << "{\"id\":" << json_escape(req_id)
        << ",\"ok\":false,\"error\":" << json_escape(err_msg) << "}";
    return emit_json_line(oss.str());
}

}  // namespace serve
}  // namespace vprot
