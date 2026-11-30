// Minimal C++ TensorRT policy/value inference server over shared memory.
// Built as a PyTorch extension; called by the Python NN-server process.
#include <torch/extension.h>

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kPlanes = 15;
constexpr int kGlobals = 14;
constexpr int kSize = 19;
constexpr int kArea = kSize * kSize;
constexpr int kPolicy = kArea + 1;

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            fprintf(stderr, "[trt] %s\n", msg);
        }
    }
};

inline float load_policy(const float* p, int i) { return p[i]; }

void run_server_impl(std::string engine_path,
                     uintptr_t feat_addr, uintptr_t glob_addr,
                     uintptr_t logits_addr, uintptr_t value_addr,
                     uintptr_t ready_addr, uintptr_t stop_addr, uintptr_t engine_ready_addr,
                     int workers, int max_batch, float timeout_s) {
    auto* feat = reinterpret_cast<uint8_t*>(feat_addr);
    auto* glob = reinterpret_cast<float*>(glob_addr);
    auto* out_logits = reinterpret_cast<float*>(logits_addr);
    auto* out_value = reinterpret_cast<float*>(value_addr);
    volatile int* ready = reinterpret_cast<volatile int*>(ready_addr);
    volatile int* stop = reinterpret_cast<volatile int*>(stop_addr);
    volatile int* engine_ready = reinterpret_cast<volatile int*>(engine_ready_addr);
    max_batch = std::max(1, std::min(max_batch, workers));

    Logger logger;
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) throw std::runtime_error("createInferRuntime failed");
    FILE* f = fopen(engine_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open engine: " + engine_path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> blob(static_cast<size_t>(sz));
    if (fread(blob.data(), 1, blob.size(), f) != blob.size()) {
        fclose(f);
        throw std::runtime_error("cannot read engine");
    }
    fclose(f);
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) throw std::runtime_error("deserializeCudaEngine failed");
    nvinfer1::IExecutionContext* ctx = engine->createExecutionContext();
    if (!ctx) throw std::runtime_error("createExecutionContext failed");

    const size_t x_elems = static_cast<size_t>(max_batch) * kPlanes * kArea;
    const size_t g_elems = static_cast<size_t>(max_batch) * kGlobals;
    const size_t p_elems = static_cast<size_t>(max_batch) * kPolicy;
    const size_t v_elems = static_cast<size_t>(max_batch) * 3;

    void *d_x = nullptr, *d_g = nullptr, *d_p = nullptr, *d_v = nullptr;
    if (cudaMalloc(&d_x, x_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_g, g_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_p, p_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_v, v_elems * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("cudaMalloc failed");
    }
    float *h_x = nullptr, *h_g = nullptr, *h_p = nullptr, *h_v = nullptr;
    if (cudaHostAlloc((void**)&h_x, x_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&h_g, g_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&h_p, p_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**)&h_v, v_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        throw std::runtime_error("cudaHostAlloc failed");
    }
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) throw std::runtime_error("cudaStreamCreate failed");
    *engine_ready = 1;

    std::vector<int> idxs;
    idxs.reserve(max_batch);
    ctx->setInputShape("x", nvinfer1::Dims4(max_batch, kPlanes, kSize, kSize));
    ctx->setInputShape("g", nvinfer1::Dims2(max_batch, kGlobals));
    ctx->setTensorAddress("x", d_x);
    ctx->setTensorAddress("g", d_g);
    ctx->setTensorAddress("policy", d_p);
    ctx->setTensorAddress("value", d_v);
    int dbg_wait = 0;
    int prof_n = 0;
    double prof_collect = 0, prof_conv = 0, prof_enq = 0, prof_sync = 0, prof_post = 0;
    while (!*stop) {
        auto t_loop = std::chrono::steady_clock::now();
        if (dbg_wait < 3) {
            int cnt = 0;
            for (int i = 0; i < workers; ++i) if (ready[i] == 1) ++cnt;
            fprintf(stderr, "[trt] wait workers=%d max=%d ready=%d\n", workers, max_batch, cnt);
            ++dbg_wait;
        }
        idxs.clear();
        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<float>(timeout_s));
        while (!*stop) {
            for (int i = 0; i < workers; ++i) {
                int expected = 1;
                if (__atomic_compare_exchange_n(
                        (int*)&ready[i],
                        &expected, 3, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    idxs.push_back(i);
                }
            }
            if (static_cast<int>(idxs.size()) >= max_batch) break;
            if (!idxs.empty() && std::chrono::steady_clock::now() >= deadline) break;
            if (idxs.empty()) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        if (idxs.empty()) continue;
        if (static_cast<int>(idxs.size()) > max_batch) idxs.resize(max_batch);
        auto t_collect = std::chrono::steady_clock::now();

        const int b = static_cast<int>(idxs.size());
        const int rb = max_batch;  // engine is built for a fixed batch=rb; pad
        static int dbg_batch = 0;
        if (dbg_batch < 5 || (dbg_batch % 100) == 0) {
            fprintf(stderr, "[trt] batch %d size %d\n", dbg_batch, b);
        }
        ++dbg_batch;
        for (int j = 0; j < b; ++j) {
            int i = idxs[j];
            const uint8_t* src = feat + static_cast<size_t>(i) * kPlanes * kArea;
            float* dst = h_x + static_cast<size_t>(j) * kPlanes * kArea;
            for (int k = 0; k < kPlanes * kArea; ++k) dst[k] = static_cast<float>(src[k]);
            std::memcpy(h_g + static_cast<size_t>(j) * kGlobals,
                        glob + static_cast<size_t>(i) * kGlobals,
                        kGlobals * sizeof(float));
        }
        auto t_conv = std::chrono::steady_clock::now();

        // Pad to the fixed engine batch with copies of the first row.
        for (int j = b; j < rb; ++j) {
            std::memcpy(h_x + static_cast<size_t>(j) * kPlanes * kArea,
                        h_x, kPlanes * kArea * sizeof(float));
            std::memcpy(h_g + static_cast<size_t>(j) * kGlobals,
                        h_g, kGlobals * sizeof(float));
        }
        cudaMemcpyAsync(d_x, h_x, static_cast<size_t>(rb) * kPlanes * kArea * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_g, h_g, static_cast<size_t>(rb) * kGlobals * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        if (!ctx->enqueueV3(stream)) throw std::runtime_error("enqueueV3 failed");
        auto t_enq = std::chrono::steady_clock::now();
        cudaMemcpyAsync(h_p, d_p, static_cast<size_t>(rb) * kPolicy * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_v, d_v, static_cast<size_t>(rb) * 3 * sizeof(float),
                        cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("cudaStreamSynchronize failed");
        auto t_sync = std::chrono::steady_clock::now();

        for (int j = 0; j < b; ++j) {
            int i = idxs[j];
            std::memcpy(out_logits + static_cast<size_t>(i) * kPolicy,
                        h_p + static_cast<size_t>(j) * kPolicy,
                        kPolicy * sizeof(float));
            float* v = h_v + static_cast<size_t>(j) * 3;
            float mx = std::max(v[0], std::max(v[1], v[2]));
            float e0 = std::exp(v[0] - mx), e1 = std::exp(v[1] - mx), e2 = std::exp(v[2] - mx);
            float s = e0 + e1 + e2;
            out_value[i] = (-e0 + e2) / s;
            ready[i] = 2;
        }
        auto t_post = std::chrono::steady_clock::now();
        auto us = [](auto a, auto b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        prof_collect += us(t_loop, t_collect);
        prof_conv += us(t_collect, t_conv);
        prof_enq += us(t_conv, t_enq);
        prof_sync += us(t_enq, t_sync);
        prof_post += us(t_sync, t_post);
        ++prof_n;
        if (prof_n % 100 == 0) {
            fprintf(stderr, "[trt] prof n=%d collect=%.0fus conv=%.0fus enq=%.0fus sync=%.0fus post=%.0fus\n",
                    prof_n, prof_collect / prof_n, prof_conv / prof_n, prof_enq / prof_n,
                    prof_sync / prof_n, prof_post / prof_n);
        }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_x); cudaFree(d_g); cudaFree(d_p); cudaFree(d_v);
    cudaFreeHost(h_x); cudaFreeHost(h_g); cudaFreeHost(h_p); cudaFreeHost(h_v);
    delete ctx;
    delete engine;
    delete runtime;
}
void run_server(std::string engine_path, uintptr_t feat, uintptr_t glob,
                uintptr_t logits, uintptr_t value, uintptr_t ready, uintptr_t stop,
                uintptr_t engine_ready, int workers, int max_batch, float timeout_s) {
    pybind11::gil_scoped_release release;
    run_server_impl(std::move(engine_path), feat, glob, logits, value, ready, stop,
                    engine_ready, workers, max_batch, timeout_s);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_server", &run_server, "Run TensorRT policy/value server");
}
