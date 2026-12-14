// Neural X-Ray tracer for littlebit-research (Inkling-2-Mini / Qwen4-35B-A3B / Qwen3.5-4B)
// Hooks into llama.cpp-next via ggml_backend_sched_eval_callback with zero changes to llama-server.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct NeuronAct {
    int32_t expert_id; // -1 for dense / residual
    int32_t idx;
    float   val;
};

struct ExpertInfo {
    int32_t id      = -1;
    float   weight  = 0.0f;
    float   norm    = 0.0f;
    float   sparsity = 0.0f; // fraction of neurons with |x| > 0.1
    std::vector<std::pair<int32_t, float>> top_neurons; // top-4 inside this expert
};

struct LayerTrace {
    std::string attn_type = "UNK"; // "FULL_ATTN" | "SSM_GDN"
    bool  is_moe     = false;
    bool  has_shexp  = false;
    bool  has_engram = false;

    float attn_norm   = 0.0f;
    float ffn_norm    = 0.0f;
    float moe_norm    = 0.0f;
    float shexp_norm  = 0.0f;
    float shexp_gate  = -1.0f;
    float engram_gate = -1.0f;
    float engram_norm = 0.0f;
    float res_norm    = 0.0f;

    float router_entropy  = -1.0f; // normalized 0..1
    float router_max_prob = 0.0f;
    int32_t n_expert_seen = 0;

    std::vector<int32_t> raw_topk;
    std::vector<float>   raw_weights;
    bool                 have_norm_weights = false;

    std::vector<ExpertInfo> experts;
    std::vector<NeuronAct>  top_neurons;    // top-K across layer FFN/MoE
    std::vector<std::pair<int32_t, float>> top_res_dims; // top-8 residual dims
    float dense_sparsity = -1.0f;
};

struct TokenProb {
    int32_t     id;
    std::string text;
    float       prob;
};

struct StepTrace {
    int32_t     step;
    std::string phase; // "prompt" or "gen"
    int32_t     token_id;
    std::string token_text;
    bool        in_think = false;
    float       chosen_prob = 0.0f;
    float       output_entropy = 0.0f;
    std::vector<TokenProb>  top_probs;
    std::vector<LayerTrace> layers;
};

struct TracerState {
    bool    active      = false;
    int32_t n_layer     = 0;
    int32_t top_neurons = 12;
    std::vector<LayerTrace> cur_layers;
    std::vector<uint8_t>    scratch;
    std::vector<float>      fbuf;

    // Detected architecture layer metadata (accumulated across steps)
    std::vector<std::string> layer_attn_types;
    std::vector<bool>        layer_is_moe;
    std::vector<bool>        layer_has_shexp;
    std::vector<bool>        layer_has_engram;
    int32_t                  detected_n_expert = 0;
    int32_t                  detected_n_expert_used = 0;
    int32_t                  detected_n_ff_exp = 0;

    void init(int32_t nl, int32_t k) {
        n_layer = nl;
        top_neurons = k;
        cur_layers.assign(nl, LayerTrace{});
        layer_attn_types.assign(nl, "UNK");
        layer_is_moe.assign(nl, false);
        layer_has_shexp.assign(nl, false);
        layer_has_engram.assign(nl, false);
    }

    void reset_step() {
        cur_layers.assign(n_layer, LayerTrace{});
    }
};

// Parse "<prefix>-<layer>" -> returns layer index or -1
static bool split_layer_name(const char * name, std::string & prefix, int32_t & il) {
    const char * dash = std::strrchr(name, '-');
    if (!dash || dash == name || *(dash + 1) == '\0') {
        prefix = name;
        il = -1;
        return false;
    }
    char * endp = nullptr;
    long v = std::strtol(dash + 1, &endp, 10);
    if (endp == dash + 1 || *endp != '\0' || v < 0) {
        prefix = name;
        il = -1;
        return false;
    }
    prefix.assign(name, dash - name);
    il = (int32_t) v;
    return true;
}

static bool is_tracked_prefix(const std::string & p) {
    return p == "ffn_moe_topk" ||
           p == "ffn_moe_weights_norm" ||
           p == "ffn_moe_weights" ||
           p == "ffn_moe_weights_scaled" ||
           p == "ffn_moe_probs" ||
           p == "ffn_moe_swiglu" ||
           p == "ffn_moe_swiglu_limited" ||
           p == "ffn_moe_silu" ||
           p == "ffn_moe_geglu" ||
           p == "ffn_moe_gelu" ||
           p == "ffn_moe_reglu" ||
           p == "ffn_moe_relu" ||
           p == "ffn_moe_relu_sqr" ||
           p == "ffn_moe_situ" ||
           p == "ffn_moe_out" ||
           p == "ffn_shexp_gated" ||
           p == "shared_expert_gate_sigmoid" ||
           p == "ffn_out" ||
           p == "ffn_swiglu" ||
           p == "ffn_silu" ||
           p == "attn_out" ||
           p == "attn_output" ||
           p == "kqv_out" ||
           p == "linear_attn_out" ||
           p == "ple_gate" ||
           p == "ple_gated_value" ||
           p == "l_last" ||
           p == "l_out";
}

static float read_elem_as_float(const uint8_t * data, ggml_type type, size_t offset) {
    switch (type) {
        case GGML_TYPE_F32:  return *(const float *) (data + offset);
        case GGML_TYPE_F16:  return ggml_fp16_to_fp32(*(const ggml_fp16_t *) (data + offset));
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*(const ggml_bf16_t *) (data + offset));
        case GGML_TYPE_I32:  return (float) *(const int32_t *) (data + offset);
        case GGML_TYPE_I64:  return (float) *(const int64_t *) (data + offset);
        default:             return 0.0f;
    }
}

static int32_t read_elem_as_i32(const uint8_t * data, ggml_type type, size_t offset) {
    if (type == GGML_TYPE_I32) return *(const int32_t *) (data + offset);
    if (type == GGML_TYPE_I64) return (int32_t) *(const int64_t *) (data + offset);
    return (int32_t) std::lround(read_elem_as_float(data, type, offset));
}

static float l2_norm_tensor_last_token(const uint8_t * data, const ggml_tensor * t) {
    // Handles [d0], [d0, n_tok], [d0, hc, n_tok]
    int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2];
    double sum2 = 0.0;
    if (ne2 > 1) {
        // [n_embd, hc, n_tokens] -> take last token i2 = ne2 - 1
        int64_t i2 = ne2 - 1;
        for (int64_t i1 = 0; i1 < ne1; ++i1) {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                float v = read_elem_as_float(data, t->type, i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0]);
                sum2 += (double) v * (double) v;
            }
        }
        // Average over hc streams for fair scale comparison
        return (float) std::sqrt(sum2 / std::max<int64_t>(1, ne1));
    } else {
        int64_t i1 = ne1 - 1;
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            float v = read_elem_as_float(data, t->type, i1 * t->nb[1] + i0 * t->nb[0]);
            sum2 += (double) v * (double) v;
        }
        return (float) std::sqrt(sum2);
    }
}

static bool trace_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (TracerState *) user_data;
    if (!st || !st->active) {
        return false;
    }

    std::string prefix;
    int32_t il = -1;
    if (!split_layer_name(t->name, prefix, il)) {
        return false;
    }
    if (il < 0 || il >= st->n_layer) {
        return false;
    }
    if (!is_tracked_prefix(prefix)) {
        return false;
    }

    if (ask) {
        return true;
    }

    if (ggml_is_quantized(t->type)) {
        return true;
    }

    const bool is_host = t->buffer ? ggml_backend_buffer_is_host(t->buffer) : true;
    const uint8_t * data = nullptr;
    if (is_host && t->data) {
        data = (const uint8_t *) t->data;
    } else {
        size_t nb = ggml_nbytes(t);
        if (nb == 0 || nb > 64 * 1024 * 1024) {
            return true;
        }
        st->scratch.resize(nb);
        ggml_backend_tensor_get(t, st->scratch.data(), 0, nb);
        data = st->scratch.data();
    }

    LayerTrace & lt = st->cur_layers[il];

    if (prefix == "ffn_moe_topk") {
        // [n_expert_used, n_tokens]
        int64_t k = t->ne[0];
        int64_t tok = t->ne[1] - 1;
        lt.is_moe = true;
        st->layer_is_moe[il] = true;
        st->detected_n_expert_used = std::max<int32_t>(st->detected_n_expert_used, (int32_t) k);
        lt.raw_topk.resize(k);
        for (int64_t i = 0; i < k; ++i) {
            lt.raw_topk[i] = read_elem_as_i32(data, t->type, tok * t->nb[1] + i * t->nb[0]);
        }
    } else if (prefix == "ffn_moe_weights_norm" || prefix == "ffn_moe_weights" || prefix == "ffn_moe_weights_scaled") {
        // Can be [1, k, n_tok] or [k, n_tok]
        if (prefix == "ffn_moe_weights" && lt.have_norm_weights) {
            return true;
        }
        if (prefix == "ffn_moe_weights_norm" || prefix == "ffn_moe_weights_scaled") {
            lt.have_norm_weights = true;
        }
        if (t->ne[0] == 1 && t->ne[1] > 1) {
            int64_t k = t->ne[1];
            int64_t tok = t->ne[2] - 1;
            lt.raw_weights.resize(k);
            for (int64_t i = 0; i < k; ++i) {
                lt.raw_weights[i] = read_elem_as_float(data, t->type, tok * t->nb[2] + i * t->nb[1]);
            }
        } else {
            int64_t k = t->ne[0];
            int64_t tok = t->ne[1] - 1;
            lt.raw_weights.resize(k);
            for (int64_t i = 0; i < k; ++i) {
                lt.raw_weights[i] = read_elem_as_float(data, t->type, tok * t->nb[1] + i * t->nb[0]);
            }
        }
    } else if (prefix == "ffn_moe_probs") {
        // [n_expert, n_tokens] or [1, n_expert, n_tokens]
        int64_t n_exp = (t->ne[0] == 1 && t->ne[1] > 1) ? t->ne[1] : t->ne[0];
        lt.n_expert_seen = (int32_t) n_exp;
        st->detected_n_expert = std::max<int32_t>(st->detected_n_expert, (int32_t) n_exp);

        st->fbuf.resize(n_exp);
        double sum = 0.0;
        float maxp = 0.0f;
        if (t->ne[0] == 1 && t->ne[1] > 1) {
            int64_t tok = t->ne[2] - 1;
            for (int64_t i = 0; i < n_exp; ++i) {
                float p = std::max(0.0f, read_elem_as_float(data, t->type, tok * t->nb[2] + i * t->nb[1]));
                st->fbuf[i] = p;
                sum += p;
                if (p > maxp) maxp = p;
            }
        } else {
            int64_t tok = t->ne[1] - 1;
            for (int64_t i = 0; i < n_exp; ++i) {
                float p = std::max(0.0f, read_elem_as_float(data, t->type, tok * t->nb[1] + i * t->nb[0]));
                st->fbuf[i] = p;
                sum += p;
                if (p > maxp) maxp = p;
            }
        }
        double H = 0.0;
        if (sum > 1e-12) {
            for (int64_t i = 0; i < n_exp; ++i) {
                double p = st->fbuf[i] / sum;
                if (p > 1e-12) H -= p * std::log(p);
            }
        }
        double maxH = (n_exp > 1) ? std::log((double) n_exp) : 1.0;
        lt.router_entropy = (float) (H / maxH);
        lt.router_max_prob = (float) (sum > 1e-12 ? (maxp / sum) : 0.0);
    } else if (prefix == "ffn_moe_swiglu" || prefix == "ffn_moe_swiglu_limited" ||
               prefix == "ffn_moe_silu" || prefix == "ffn_moe_geglu" || prefix == "ffn_moe_gelu" ||
               prefix == "ffn_moe_reglu" || prefix == "ffn_moe_relu" || prefix == "ffn_moe_relu_sqr" ||
               prefix == "ffn_moe_situ") {
        // [n_ff, n_expert_used, n_tokens]
        int64_t n_ff = t->ne[0];
        int64_t k    = t->ne[1];
        int64_t tok  = t->ne[2] - 1;
        st->detected_n_ff_exp = std::max<int32_t>(st->detected_n_ff_exp, (int32_t) n_ff);

        lt.experts.resize(k);
        std::vector<NeuronAct> all_top;
        all_top.reserve(k * 6);

        for (int64_t e = 0; e < k; ++e) {
            int32_t eid = (e < (int64_t) lt.raw_topk.size()) ? lt.raw_topk[e] : (int32_t) e;
            float   ew  = (e < (int64_t) lt.raw_weights.size()) ? lt.raw_weights[e] : 0.0f;
            double sum2 = 0.0;
            int64_t active_cnt = 0;

            std::vector<std::pair<int32_t, float>> etop;
            etop.reserve(8);

            size_t base_off = tok * t->nb[2] + e * t->nb[1];
            for (int64_t j = 0; j < n_ff; ++j) {
                float v = read_elem_as_float(data, t->type, base_off + j * t->nb[0]);
                sum2 += (double) v * (double) v;
                float av = std::fabs(v);
                if (av > 0.1f) active_cnt++;
                if (etop.size() < 4) {
                    etop.push_back({(int32_t) j, v});
                } else {
                    size_t min_idx = 0;
                    float min_av = std::fabs(etop[0].second);
                    for (size_t m = 1; m < etop.size(); ++m) {
                        float ma = std::fabs(etop[m].second);
                        if (ma < min_av) { min_av = ma; min_idx = m; }
                    }
                    if (av > min_av) {
                        etop[min_idx] = {(int32_t) j, v};
                    }
                }
            }
            std::sort(etop.begin(), etop.end(), [](const auto & a, const auto & b) {
                return std::fabs(a.second) > std::fabs(b.second);
            });

            ExpertInfo info;
            info.id       = eid;
            info.weight   = ew;
            info.norm     = (float) std::sqrt(sum2);
            info.sparsity = (float) active_cnt / (float) std::max<int64_t>(1, n_ff);
            info.top_neurons = etop;
            lt.experts[e] = std::move(info);

            for (const auto & p : etop) {
                all_top.push_back({eid, p.first, p.second});
            }
        }

        std::sort(all_top.begin(), all_top.end(), [](const NeuronAct & a, const NeuronAct & b) {
            return std::fabs(a.val) > std::fabs(b.val);
        });
        if ((int32_t) all_top.size() > st->top_neurons) {
            all_top.resize(st->top_neurons);
        }
        lt.top_neurons = std::move(all_top);
    } else if (prefix == "ffn_swiglu" || prefix == "ffn_silu") {
        // Dense FFN (e.g. Qwen3.5-4B) or shared expert inner neurons if not MoE
        if (!lt.is_moe) {
            int64_t n_ff = t->ne[0];
            int64_t tok  = t->ne[1] - 1;
            int64_t active_cnt = 0;
            std::vector<NeuronAct> top;
            top.reserve(st->top_neurons + 1);
            for (int64_t j = 0; j < n_ff; ++j) {
                float v = read_elem_as_float(data, t->type, tok * t->nb[1] + j * t->nb[0]);
                float av = std::fabs(v);
                if (av > 0.1f) active_cnt++;
                if ((int32_t) top.size() < st->top_neurons) {
                    top.push_back({-1, (int32_t) j, v});
                } else {
                    size_t min_idx = 0;
                    float min_av = std::fabs(top[0].val);
                    for (size_t m = 1; m < top.size(); ++m) {
                        float ma = std::fabs(top[m].val);
                        if (ma < min_av) { min_av = ma; min_idx = m; }
                    }
                    if (av > min_av) {
                        top[min_idx] = {-1, (int32_t) j, v};
                    }
                }
            }
            std::sort(top.begin(), top.end(), [](const NeuronAct & a, const NeuronAct & b) {
                return std::fabs(a.val) > std::fabs(b.val);
            });
            lt.top_neurons = std::move(top);
            lt.dense_sparsity = (float) active_cnt / (float) std::max<int64_t>(1, n_ff);
        }
    } else if (prefix == "ffn_moe_out") {
        lt.moe_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "ffn_shexp_gated") {
        lt.has_shexp = true;
        st->layer_has_shexp[il] = true;
        lt.shexp_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "shared_expert_gate_sigmoid") {
        lt.has_shexp = true;
        st->layer_has_shexp[il] = true;
        int64_t tok = t->ne[1] - 1;
        double sum = 0.0;
        for (int64_t i = 0; i < t->ne[0]; ++i) {
            sum += read_elem_as_float(data, t->type, tok * t->nb[1] + i * t->nb[0]);
        }
        lt.shexp_gate = (float) (sum / std::max<int64_t>(1, t->ne[0]));
    } else if (prefix == "ffn_out") {
        lt.ffn_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "attn_out" || prefix == "attn_output" || prefix == "kqv_out") {
        lt.attn_type = "FULL_ATTN";
        st->layer_attn_types[il] = "FULL_ATTN";
        lt.attn_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "linear_attn_out") {
        lt.attn_type = "SSM_GDN";
        st->layer_attn_types[il] = "SSM_GDN";
        lt.attn_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "ple_gate") {
        lt.has_engram = true;
        st->layer_has_engram[il] = true;
        // [1, hc, n_tokens]
        int64_t tok = t->ne[2] - 1;
        int64_t hc  = std::max<int64_t>(1, t->ne[1]);
        double sum = 0.0;
        for (int64_t h = 0; h < hc; ++h) {
            sum += read_elem_as_float(data, t->type, tok * t->nb[2] + h * t->nb[1]);
        }
        lt.engram_gate = (float) (sum / hc);
    } else if (prefix == "ple_gated_value") {
        lt.has_engram = true;
        st->layer_has_engram[il] = true;
        lt.engram_norm = l2_norm_tensor_last_token(data, t);
    } else if (prefix == "l_last" || prefix == "l_out") {
        lt.res_norm = l2_norm_tensor_last_token(data, t);
        // Extract top-8 residual channels (averaged over hc if 3D)
        int64_t n_embd = t->ne[0];
        std::vector<std::pair<int32_t, float>> rtop;
        rtop.reserve(9);
        if (t->ne[2] > 1 || (prefix == "l_last" && t->ne[1] <= 8)) {
            int64_t hc = t->ne[1];
            int64_t tok = t->ne[2] - 1;
            for (int64_t d = 0; d < n_embd; ++d) {
                double s = 0.0;
                for (int64_t h = 0; h < hc; ++h) {
                    s += read_elem_as_float(data, t->type, tok * t->nb[2] + h * t->nb[1] + d * t->nb[0]);
                }
                float v = (float) (s / std::max<int64_t>(1, hc));
                float av = std::fabs(v);
                if (rtop.size() < 8) {
                    rtop.push_back({(int32_t) d, v});
                } else {
                    size_t mi = 0; float mv = std::fabs(rtop[0].second);
                    for (size_t m = 1; m < rtop.size(); ++m) {
                        if (std::fabs(rtop[m].second) < mv) { mv = std::fabs(rtop[m].second); mi = m; }
                    }
                    if (av > mv) rtop[mi] = {(int32_t) d, v};
                }
            }
        } else {
            int64_t tok = t->ne[1] - 1;
            for (int64_t d = 0; d < n_embd; ++d) {
                float v = read_elem_as_float(data, t->type, tok * t->nb[1] + d * t->nb[0]);
                float av = std::fabs(v);
                if (rtop.size() < 8) {
                    rtop.push_back({(int32_t) d, v});
                } else {
                    size_t mi = 0; float mv = std::fabs(rtop[0].second);
                    for (size_t m = 1; m < rtop.size(); ++m) {
                        if (std::fabs(rtop[m].second) < mv) { mv = std::fabs(rtop[m].second); mi = m; }
                    }
                    if (av > mv) rtop[mi] = {(int32_t) d, v};
                }
            }
        }
        std::sort(rtop.begin(), rtop.end(), [](const auto & a, const auto & b) {
            return std::fabs(a.second) > std::fabs(b.second);
        });
        lt.top_res_dims = std::move(rtop);
    }

    return true;
}

static void finalize_step_layers(std::vector<LayerTrace> & layers) {
    for (auto & lt : layers) {
        if (lt.experts.empty() && !lt.raw_topk.empty()) {
            // Fallback if ffn_moe_swiglu wasn't captured
            size_t k = lt.raw_topk.size();
            lt.experts.resize(k);
            for (size_t i = 0; i < k; ++i) {
                lt.experts[i].id = lt.raw_topk[i];
                lt.experts[i].weight = (i < lt.raw_weights.size()) ? lt.raw_weights[i] : 0.0f;
            }
        } else if (!lt.experts.empty() && !lt.raw_weights.empty()) {
            // Ensure normalized weights applied (weights may arrive after or before swiglu)
            for (size_t i = 0; i < lt.experts.size() && i < lt.raw_weights.size(); ++i) {
                lt.experts[i].weight = lt.raw_weights[i];
            }
        }
        std::sort(lt.experts.begin(), lt.experts.end(), [](const ExpertInfo & a, const ExpertInfo & b) {
            return a.weight > b.weight;
        });
    }
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    out.push_back('"');
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        unsigned char c = (unsigned char) s[i];
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back((char) c);
                    }
            }
            i += 1;
        } else {
            // Validate UTF-8 multi-byte sequence; escape broken BPE byte fragments safely
            size_t len = 0;
            if ((c & 0xE0) == 0xC0 && c >= 0xC2 && i + 1 < n && ((unsigned char) s[i+1] & 0xC0) == 0x80) {
                len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
                       ((unsigned char) s[i+1] & 0xC0) == 0x80 && ((unsigned char) s[i+2] & 0xC0) == 0x80) {
                len = 3;
            } else if ((c & 0xF8) == 0xF0 && c <= 0xF4 && i + 3 < n &&
                       ((unsigned char) s[i+1] & 0xC0) == 0x80 && ((unsigned char) s[i+2] & 0xC0) == 0x80 &&
                       ((unsigned char) s[i+3] & 0xC0) == 0x80) {
                len = 4;
            }
            if (len > 0) {
                out.append(s, i, len);
                i += len;
            } else {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
                i += 1;
            }
        }
    }
    out.push_back('"');
    return out;
}

static std::string fmt_f(float v, int prec = 4) {
    if (!std::isfinite(v)) return "0";
    char buf[32];
    snprintf(buf, sizeof(buf), "%.*f", prec, v);
    // trim trailing zeros
    char * dot = std::strchr(buf, '.');
    if (dot) {
        char * end = buf + std::strlen(buf) - 1;
        while (end > dot && *end == '0') *end-- = '\0';
        if (end == dot) *end = '\0';
    }
    if (std::strcmp(buf, "-0") == 0) return "0";
    return std::string(buf);
}

static void compute_logits_stats(
        const float * logits, int32_t n_vocab,
        const llama_vocab * vocab,
        int32_t & best_tok, float & chosen_prob, float & entropy,
        std::vector<TokenProb> & top_probs, int topk = 8) {
    float max_l = logits[0];
    best_tok = 0;
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            best_tok = i;
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_l));
    }
    double log_z = max_l + std::log(sum_exp);
    double H = 0.0;

    std::vector<std::pair<int32_t, float>> top;
    top.reserve(topk + 1);
    for (int32_t i = 0; i < n_vocab; ++i) {
        double p = std::exp((double) logits[i] - log_z);
        if (p > 1e-12) {
            H -= p * std::log(p);
        }
        float pf = (float) p;
        if ((int) top.size() < topk) {
            top.push_back({i, pf});
        } else {
            size_t mi = 0;
            for (size_t m = 1; m < top.size(); ++m) {
                if (top[m].second < top[mi].second) mi = m;
            }
            if (pf > top[mi].second) top[mi] = {i, pf};
        }
    }
    std::sort(top.begin(), top.end(), [](const auto & a, const auto & b) {
        return a.second > b.second;
    });
    chosen_prob = (float) std::exp((double) logits[best_tok] - log_z);
    entropy = (float) H;
    top_probs.clear();
    for (const auto & p : top) {
        top_probs.push_back({p.first, common_token_to_piece(vocab, p.first, true), p.second});
    }
}

int main(int argc, char ** argv) {
    std::string trace_out     = "trace.json";
    int32_t     trace_prompt  = 10;
    int32_t     top_neurons   = 12;
    int32_t     max_gen       = 64;
    bool        use_chat      = true;
    bool        enable_think  = true;
    std::string system_prompt = "You are a concise, precise assistant.";
    std::string user_prompt;
    std::string trace_label;

    // Extract custom flags before passing remaining argv to common_params_parse
    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--trace-out" && i + 1 < argc) {
            trace_out = argv[++i];
        } else if (a == "--trace-prompt" && i + 1 < argc) {
            trace_prompt = std::atoi(argv[++i]);
        } else if (a == "--top-neurons" && i + 1 < argc) {
            top_neurons = std::atoi(argv[++i]);
        } else if (a == "--max-gen" && i + 1 < argc) {
            max_gen = std::atoi(argv[++i]);
        } else if (a == "--raw") {
            use_chat = false;
        } else if (a == "--no-think") {
            enable_think = false;
        } else if (a == "--system" && i + 1 < argc) {
            system_prompt = argv[++i];
        } else if (a == "--label" && i + 1 < argc) {
            trace_label = argv[++i];
        } else if (a == "--user" && i + 1 < argc) {
            user_prompt = argv[++i];
        } else {
            llama_argv.push_back(argv[i]);
        }
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    if (user_prompt.empty()) {
        user_prompt = params.prompt;
    }
    if (user_prompt.empty()) {
        fprintf(stderr, "ERROR: provide prompt via -p or --user\n");
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();

    llama_backend_init();
    llama_numa_init(params.numa);

    TracerState tracer;
    params.cb_eval = trace_cb_eval;
    params.cb_eval_user_data = &tracer;
    params.warmup = false;
    params.n_predict = max_gen;
    if (params.n_ctx == 0) params.n_ctx = 4096;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) {
        fprintf(stderr, "ERROR: failed to initialize model/context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    char mname_buf[256] = {0};
    llama_model_meta_val_str(model, "general.name", mname_buf, sizeof(mname_buf));

    tracer.init(n_layer, top_neurons);

    // Format prompt with chat template if requested
    std::string formatted_prompt = user_prompt;
    if (use_chat) {
        auto tmpls = common_chat_templates_init(model, params.chat_template);
        common_chat_templates_inputs inputs;
        if (!system_prompt.empty()) {
            common_chat_msg sm; sm.role = "system"; sm.content = system_prompt;
            inputs.messages.push_back(sm);
        }
        common_chat_msg um; um.role = "user"; um.content = user_prompt;
        inputs.messages.push_back(um);
        inputs.add_generation_prompt = true;
        inputs.enable_thinking = enable_think;
        if (!enable_think) {
            inputs.chat_template_kwargs["reasoning_effort"] = "\"off\"";
        }
        try {
            auto cparams = common_chat_templates_apply(tmpls.get(), inputs);
            formatted_prompt = cparams.prompt.str();
        } catch (const std::exception & e) {
            fprintf(stderr, "WARN: chat template failed (%s), falling back to raw prompt\n", e.what());
        }
    }

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> prompt_toks = common_tokenize(ctx, formatted_prompt, add_bos, true);
    if (prompt_toks.empty()) {
        fprintf(stderr, "ERROR: empty tokenized prompt\n");
        return 1;
    }

    fprintf(stderr, "[llama-trace] model=%s arch=%s layers=%d embd=%d prompt_toks=%zu max_gen=%d\n",
            mname_buf, arch_buf, n_layer, n_embd, prompt_toks.size(), max_gen);

    int32_t n_trace_p = std::min<int32_t>((int32_t) prompt_toks.size(), std::max<int32_t>(1, trace_prompt));
    int32_t n_fast_p  = (int32_t) prompt_toks.size() - n_trace_p;

    // 1. Fast prefill of prompt prefix without tracing
    if (n_fast_p > 0) {
        tracer.active = false;
        std::vector<llama_token> prefix(prompt_toks.begin(), prompt_toks.begin() + n_fast_p);
        common_batch batch = common_batch_get_one(ctx, prefix);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "ERROR: prefill failed\n");
            return 1;
        }
    }

    std::vector<StepTrace> steps;
    steps.reserve(n_trace_p + max_gen);

    bool in_think = false;
    std::string generated_text;
    int32_t next_tok = -1;
    float   next_chosen_prob = 0.0f;
    float   next_entropy = 0.0f;
    std::vector<TokenProb> next_top_probs;

    // 2. Step-by-step traced tail of prompt
    for (int32_t i = n_fast_p; i < (int32_t) prompt_toks.size(); ++i) {
        tracer.reset_step();
        tracer.active = true;
        llama_token tok = prompt_toks[i];
        common_batch batch = common_batch_get_one(ctx, &tok, 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "ERROR: prompt token %d failed\n", i);
            return 1;
        }
        tracer.active = false;

        std::string piece = common_token_to_piece(vocab, tok, true);
        if (piece.find("<think>") != std::string::npos) in_think = true;

        StepTrace st;
        st.step = (int32_t) steps.size();
        st.phase = "prompt";
        st.token_id = tok;
        st.token_text = piece;
        st.in_think = in_think;
        st.layers = std::move(tracer.cur_layers);
        finalize_step_layers(st.layers);

        const float * logits = llama_get_logits_ith(ctx, -1);
        if (logits) {
            compute_logits_stats(logits, n_vocab, vocab, next_tok, next_chosen_prob, next_entropy, next_top_probs, 8);
            st.output_entropy = next_entropy;
            st.top_probs = next_top_probs;
            st.chosen_prob = next_chosen_prob;
        }
        steps.push_back(std::move(st));
    }

    // 3. Autoregressive traced generation (greedy for exact reproducibility)
    for (int32_t g = 0; g < max_gen; ++g) {
        if (next_tok < 0 || llama_vocab_is_eog(vocab, next_tok)) {
            break;
        }
        llama_token cur_tok = next_tok;
        std::string piece = common_token_to_piece(vocab, cur_tok, true);
        generated_text += piece;
        if (piece.find("<think>") != std::string::npos) in_think = true;
        bool step_in_think = in_think;
        if (piece.find("</think>") != std::string::npos) in_think = false;

        float cur_prob = next_chosen_prob;
        float cur_ent  = next_entropy;
        auto  cur_top  = next_top_probs;

        tracer.reset_step();
        tracer.active = true;
        common_batch batch = common_batch_get_one(ctx, &cur_tok, 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "ERROR: gen step %d failed\n", g);
            break;
        }
        tracer.active = false;

        StepTrace st;
        st.step = (int32_t) steps.size();
        st.phase = "gen";
        st.token_id = cur_tok;
        st.token_text = piece;
        st.in_think = step_in_think;
        st.chosen_prob = cur_prob;
        st.output_entropy = cur_ent;
        st.top_probs = std::move(cur_top);
        st.layers = std::move(tracer.cur_layers);
        finalize_step_layers(st.layers);
        steps.push_back(std::move(st));

        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) break;
        compute_logits_stats(logits, n_vocab, vocab, next_tok, next_chosen_prob, next_entropy, next_top_probs, 8);
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    // Write compact JSON trace
    std::ofstream out(trace_out);
    if (!out) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", trace_out.c_str());
        return 1;
    }

    out << "{\n";
    out << "  \"meta\": {\n";
    out << "    \"label\": " << json_escape(trace_label.empty() ? user_prompt.substr(0, 64) : trace_label) << ",\n";
    out << "    \"model_path\": " << json_escape(params.model.path) << ",\n";
    out << "    \"model_name\": " << json_escape(mname_buf) << ",\n";
    out << "    \"arch\": " << json_escape(arch_buf) << ",\n";
    out << "    \"n_layer\": " << n_layer << ",\n";
    out << "    \"n_embd\": " << n_embd << ",\n";
    out << "    \"n_vocab\": " << n_vocab << ",\n";
    out << "    \"n_expert\": " << tracer.detected_n_expert << ",\n";
    out << "    \"n_expert_used\": " << tracer.detected_n_expert_used << ",\n";
    out << "    \"n_ff_exp\": " << tracer.detected_n_ff_exp << ",\n";
    out << "    \"prompt\": " << json_escape(user_prompt) << ",\n";
    out << "    \"system\": " << json_escape(system_prompt) << ",\n";
    out << "    \"enable_think\": " << (enable_think ? "true" : "false") << ",\n";
    out << "    \"prompt_tokens\": " << prompt_toks.size() << ",\n";
    out << "    \"generated_text\": " << json_escape(generated_text) << ",\n";
    out << "    \"elapsed_s\": " << fmt_f((float) elapsed_s, 2) << ",\n";
    out << "    \"layers_meta\": [";
    for (int32_t il = 0; il < n_layer; ++il) {
        if (il) out << ",";
        out << "{\"i\":" << il
            << ",\"attn\":" << json_escape(tracer.layer_attn_types[il])
            << ",\"moe\":" << (tracer.layer_is_moe[il] ? "true" : "false")
            << ",\"shexp\":" << (tracer.layer_has_shexp[il] ? "true" : "false")
            << ",\"engram\":" << (tracer.layer_has_engram[il] ? "true" : "false") << "}";
    }
    out << "]\n  },\n";

    out << "  \"steps\": [\n";
    for (size_t si = 0; si < steps.size(); ++si) {
        const auto & s = steps[si];
        out << "    {\"step\":" << s.step
            << ",\"phase\":" << json_escape(s.phase)
            << ",\"id\":" << s.token_id
            << ",\"text\":" << json_escape(s.token_text)
            << ",\"think\":" << (s.in_think ? "true" : "false")
            << ",\"prob\":" << fmt_f(s.chosen_prob, 4)
            << ",\"ent\":" << fmt_f(s.output_entropy, 4)
            << ",\"top\":[";
        for (size_t ti = 0; ti < s.top_probs.size(); ++ti) {
            if (ti) out << ",";
            out << "[" << json_escape(s.top_probs[ti].text) << "," << s.top_probs[ti].id << "," << fmt_f(s.top_probs[ti].prob, 4) << "]";
        }
        out << "],\"L\":[";
        for (int32_t il = 0; il < n_layer; ++il) {
            const auto & l = s.layers[il];
            if (il) out << ",";
            out << "{\"a\":" << fmt_f(l.attn_norm, 3)
                << ",\"f\":" << fmt_f(l.ffn_norm, 3)
                << ",\"m\":" << fmt_f(l.moe_norm, 3)
                << ",\"sn\":" << fmt_f(l.shexp_norm, 3)
                << ",\"sg\":" << fmt_f(l.shexp_gate, 4)
                << ",\"eg\":" << fmt_f(l.engram_gate, 4)
                << ",\"en\":" << fmt_f(l.engram_norm, 3)
                << ",\"r\":" << fmt_f(l.res_norm, 3)
                << ",\"re\":" << fmt_f(l.router_entropy, 4)
                << ",\"rm\":" << fmt_f(l.router_max_prob, 4)
                << ",\"e\":[";
            for (size_t ei = 0; ei < l.experts.size(); ++ei) {
                if (ei) out << ",";
                const auto & ex = l.experts[ei];
                out << "[" << ex.id << "," << fmt_f(ex.weight, 4) << "," << fmt_f(ex.norm, 2) << "," << fmt_f(ex.sparsity, 3) << "]";
            }
            out << "],\"n\":[";
            for (size_t ni = 0; ni < l.top_neurons.size(); ++ni) {
                if (ni) out << ",";
                const auto & na = l.top_neurons[ni];
                out << "[" << na.expert_id << "," << na.idx << "," << fmt_f(na.val, 3) << "]";
            }
            out << "],\"rd\":[";
            for (size_t ri = 0; ri < l.top_res_dims.size(); ++ri) {
                if (ri) out << ",";
                out << "[" << l.top_res_dims[ri].first << "," << fmt_f(l.top_res_dims[ri].second, 2) << "]";
            }
            out << "]}";
        }
        out << "]}" << (si + 1 < steps.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();

    fprintf(stderr, "[llama-trace] saved %zu steps -> %s (%.2fs)\n", steps.size(), trace_out.c_str(), elapsed_s);

    llama_backend_free();
    return 0;
}
