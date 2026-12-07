#include "prefill_device.h"
#include "ggml-alloc.h"
#include <array>
#include <cstdio>

int main() {
    ggml_backend_load_all();
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) return 1;
    auto buft = ggml_backend_dev_buffer_type(dev);
    auto * ctx = ggml_init({ggml_tensor_overhead() * 4, nullptr, true});
    auto * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer) { ggml_free(ctx); return 2; }
    std::array<float, 32> input{}, output{};
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(i) + .25f;
    ggml_backend_tensor_set(t, input.data(), 0, sizeof(input));
    const auto data = t->data;
    const auto extra = t->extra;
    int rc = 0;
    {
        bmoe::detail::PrefillDevice prefill;
        std::string where, error;
        if (!prefill.init_state(dev, {t}, where, error) || prefill.state_bytes() != 0 ||
            t->buffer != buffer || t->data != data || t->extra != extra ||
            where.find("no copy") == std::string::npos) rc = 3;
        ggml_backend_tensor_get(t, output.data(), 0, sizeof(output));
        if (output != input) rc = 4;
    }
    ggml_backend_tensor_get(t, output.data(), 0, sizeof(output));
    if (t->buffer != buffer || t->data != data || output != input) rc = 5;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    std::printf("%s: identical host state allocation and data retained\n", rc ? "FAIL" : "PASS");
    return rc;
}
