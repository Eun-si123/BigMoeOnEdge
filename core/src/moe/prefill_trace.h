#pragma once
// Bounded, opt-in observation of named F32 graph nodes. Trace only on a failed
// confirmation replay: extra scheduler barriers may change the observed graph.
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

namespace bmoe {
class PrefillTrace {
    struct Sample {
        std::string key, name, op, backend;
        std::vector<float> values;
        int layer=-1;
    };
    std::vector<Sample> host_, device_;
    std::map<std::string, unsigned> counts_;
    bool device_pass_ = false;
    size_t omitted_ = 0;
public:
    void begin(bool device) { device_pass_ = device; counts_.clear(); }
    bool wants(const ggml_tensor * t) const {
        return t && t->name[0] && t->type == GGML_TYPE_F32 &&
            t->op != GGML_OP_NONE && !t->view_src && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE && t->op != GGML_OP_VIEW &&
            ggml_is_contiguous(t) && ggml_nbytes(t) <= 4*1024*1024;
    }
    void observe(ggml_tensor * t, int layer=-1) {
        if (!wants(t) || !t->buffer || !t->data) return;
        auto & out = device_pass_ ? device_ : host_;
        if (out.size() >= 8192) { ++omitted_; return; }
        std::string key = std::string(t->name) + "|" + ggml_op_name(t->op);
        for (auto n : t->ne) key += "|" + std::to_string(n);
        key += "#" + std::to_string(counts_[key]++);
        Sample s{key, t->name, ggml_op_name(t->op), ggml_backend_buffer_name(t->buffer), {}, layer};
        std::vector<float> bytes((size_t) ggml_nelements(t));
        if (bytes.empty()) return;
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size()*sizeof(float));
        const size_t n = std::min<size_t>(256, bytes.size());
        for (size_t i = 0; i < n; ++i)
            s.values.push_back(bytes[i * bytes.size() / n]);
        out.push_back(std::move(s));
    }
    std::string report() const {
        std::map<std::string, const Sample *> candidates;
        for (const auto & d : device_) candidates.emplace(d.key, &d);
        std::ostringstream out;
        std::map<int, std::string> layers;
        size_t matched=0, missing=0, divergent=0;
        bool first=false;
        for (const auto & h : host_) {
            auto it=candidates.find(h.key);
            if (it==candidates.end() || h.values.size()!=it->second->values.size()) {
                ++missing;
                if (h.layer>=0) layers[h.layer] = "unmatched " + h.name;
                continue;
            }
            ++matched;
            const auto & d=*it->second;
            double e=0, norm=0, peak=0;
            bool finite=true;
            for (size_t i=0;i<h.values.size();++i) {
                const double a=h.values[i], b=d.values[i], delta=a-b;
                finite &= std::isfinite(a) && std::isfinite(b);
                e+=delta*delta; norm+=a*a; peak=std::max(peak,std::abs(delta));
            }
            const double nmse=e/std::max(norm,1e-20);
            if (h.layer>=0) {
                std::ostringstream v; v << nmse << " " << h.name;
                layers[h.layer] = v.str();
            }
            if (!finite || nmse>1e-3) {
                ++divergent;
                if (!first || divergent<=12) {
                    out << (first ? "Divergence: " : "First sampled divergence: ") << h.name
                        << " layer=" << h.layer << " op=" << h.op << " host=" << h.backend << " device-pass=" << d.backend
                        << " NMSE=" << nmse << " max_abs=" << peak << " finite=" << finite << "\n";
                    first=true;
                }
            }
        }
        if (!first) out << "No sampled node exceeded NMSE 0.001; not proof of equivalence.\n";
        out << "Last sampled node per layer (NMSE; not necessarily the graph layer end):\n";
        for (const auto & l : layers) out << " layer=" << l.first << ":" << l.second << "\n";
        out << "Trace coverage: host=" << host_.size() << " device=" << device_.size()
            << " matched=" << matched << " missing-host-keys=" << missing
            << " unmatched-device-keys=" << device_.size()-matched << " divergent=" << divergent
            << " cap-omitted=" << omitted_ << "\n";
        out << "Only contiguous named F32 nodes <=4 MiB, up to 256 samples/node; order is host traversal, not causal proof. Extra barriers may mask errors.";
        return out.str();
    }
};
}
