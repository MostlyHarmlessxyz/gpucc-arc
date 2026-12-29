#pragma once

#include "gpu_runtime.hpp"
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace gpu {

// ocloc native images use the same queue, context and event timer as SYCL kernels.
class NativeKernel {
    sycl::kernel kernel_;
    mutable DeviceBuffer<uint8_t> args_;

    static sycl::kernel load(const unsigned char* bytes, size_t size, const char* entry) {
        if (!bytes || !size || !entry || !*entry)
            throw std::invalid_argument("missing native GPU image or entry point");
        constexpr auto backend = sycl::backend::ext_oneapi_level_zero;
        auto context = queue().get_context();
        auto device = sycl::get_native<backend>(queue().get_device());
        auto check = [entry](ze_result_t result, const char* operation) {
            if (result == ZE_RESULT_SUCCESS) return;
            char code[16];
            std::snprintf(code, sizeof(code), "0x%x", static_cast<unsigned>(result));
            auto message = std::string(entry) + ": " + operation + " failed: " + code;
            if (result == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)
                throw MemoryError(message);
            throw std::runtime_error(message);
        };

        ze_module_desc_t image{ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, ZE_MODULE_FORMAT_NATIVE,
                               size, bytes, nullptr, nullptr};
        ze_module_handle_t module = nullptr;
        check(zeModuleCreate(sycl::get_native<backend>(context), device, &image, &module, nullptr),
              "zeModuleCreate");
        // Guard each native handle until SYCL takes ownership. The kernel
        // retains its bundle, including while a submission is in flight.
        std::unique_ptr<_ze_module_handle_t, decltype(&zeModuleDestroy)> module_guard(module, zeModuleDestroy);
        auto bundle = sycl::make_kernel_bundle<backend, sycl::bundle_state::executable>({module}, context);
        module_guard.release();

        ze_kernel_desc_t desc{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, entry};
        ze_kernel_handle_t kernel = nullptr;
        check(zeKernelCreate(module, &desc, &kernel), "zeKernelCreate");
        std::unique_ptr<_ze_kernel_handle_t, decltype(&zeKernelDestroy)> kernel_guard(kernel, zeKernelDestroy);
        check(zeKernelSetIndirectAccess(kernel, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
              "zeKernelSetIndirectAccess");
        auto result = sycl::make_kernel<backend>({bundle, kernel}, context);
        kernel_guard.release();
        return result;
    }

public:
    NativeKernel(const unsigned char* bytes, size_t size, const char* entry)
        : kernel_(load(bytes, size, entry)) {}

    void launch(void* args_device_usm, size_t workers) const {
        if (!workers) return;
        if (!args_device_usm) throw std::invalid_argument("null native GPU kernel arguments");
        KernelTimer::record(queue().submit([&](sycl::handler& h) {
            h.set_arg(0, args_device_usm);
            h.parallel_for(sycl::nd_range<1>(workers, 1), kernel_);
        }));
    }

    void release_args() const { args_.release(); }

    template<class Work>
    void run(const Work& work, size_t workers) const {
        static_assert(std::is_trivially_copyable_v<Work>);
        static_assert(alignof(Work) <= 64);
        if (!workers) return;
        // The runtime queue is in-order, so this upload cannot overwrite
        // arguments still being read by an earlier submission of this kernel.
        auto* dst = args_.ensure(sizeof(Work));
        gpu::memcpy(dst, &work, sizeof(Work));
        launch(dst, workers);
    }
};

// The explicit-stack path remains available for comparison and deep inputs.
inline bool native_parser(bool functions) {
    const char* mode = std::getenv("GPUCC_XE_PARSER");
    if (!mode || !std::strcmp(mode, "native")) return true;
    if (!std::strcmp(mode, "stack")) return false;
    if (!std::strcmp(mode, "decl")) return !functions;
    throw std::invalid_argument("GPUCC_XE_PARSER must be native, decl or stack");
}

} // namespace gpu
