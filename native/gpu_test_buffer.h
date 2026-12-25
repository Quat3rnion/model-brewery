#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define TEST_API(name) hip##name
#else
#include <cuda_runtime.h>
#define TEST_API(name) cuda##name
#endif

namespace gpu_test {

// Test-only storage for writable FP32 arguments. Keep the payload aligned
// and put a different byte pattern on either side of the NaN poison.
class Buffer {
    static constexpr std::size_t guard = 64;
    static constexpr unsigned char canary = 0xa5;
    unsigned char* base = nullptr;
    std::size_t bytes;

    static void check(TEST_API(Error_t) error) {
        if (error != TEST_API(Success)) {
            std::fprintf(stderr, "GPU test buffer: %s\n", TEST_API(GetErrorString)(error));
            std::exit(1);
        }
    }

public:
    explicit Buffer(std::size_t count) : bytes(count * sizeof(float)) {
        if (bytes) check(TEST_API(Malloc)(reinterpret_cast<void**>(&base), bytes + 2 * guard));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (base) check(TEST_API(Free)(base)); }

    float* data() const { return base ? reinterpret_cast<float*>(base + guard) : nullptr; }

    void poison(TEST_API(Stream_t) stream) {
        if (!base) return;
        check(TEST_API(MemsetAsync)(base, canary, bytes + 2 * guard, stream));
        check(TEST_API(MemsetAsync)(data(), 0xff, bytes, stream));
        // On gfx1036 the first Gyro launch otherwise left both guards zero.
        check(TEST_API(StreamSynchronize)(stream));
    }

    // Call after stream synchronization. A rejected launch must leave even
    // the payload intact. For a valid launch the fixture checks the result.
    void verify(bool rejected, float* result = nullptr) const {
        if (!base) return;
        std::vector<unsigned char> host(bytes + 2 * guard);
        check(TEST_API(Memcpy)(host.data(), base, host.size(), TEST_API(MemcpyDeviceToHost)));
        for (std::size_t i = 0; i < host.size(); ++i) {
            const bool outside = i < guard || i >= guard + bytes;
            if ((outside && host[i] != canary) || (!outside && rejected && host[i] != 0xff)) {
                std::fprintf(stderr, "GPU %s modified at byte %zu\n",
                             outside ? "buffer guard" : "rejected launch payload", i);
                std::exit(1);
            }
        }
        if (result) std::memcpy(result, host.data() + guard, bytes);
    }
};

}  // namespace gpu_test
#undef TEST_API
