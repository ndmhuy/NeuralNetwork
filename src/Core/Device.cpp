#include "nn/Core/Device.hpp"
#include "nn/Compute/CPUBackend.hpp"
#include <stdexcept>
#include <iostream>

// NN_ENABLE_METAL gates the Metal GPU backend.
//
// Default OFF when undefined, deliberately: it makes the library compile as a
// pure-C++ unit from the .cpp sources alone (e.g.
// `clang++ $(find src -name '*.cpp')`), which is how downstream projects vendor
// it. MetalBackend lives in a .mm translation unit, so a bare .cpp build would
// otherwise fail to link. This project's CMakeLists opts in with
// -DNN_ENABLE_METAL=1 on Apple platforms.
//
// With Metal disabled, Device::metal() still exists and still resolves — it
// returns a CPU-backed device and warns once — so calling code keeps compiling
// and running unchanged.
#ifndef NN_ENABLE_METAL
#define NN_ENABLE_METAL 0
#endif

#if NN_ENABLE_METAL
#include "nn/Compute/MetalBackend.hpp"
#endif

namespace nn {

namespace {
    Device* g_activeDevice = nullptr;
    std::unique_ptr<Backend> g_activeBackend = nullptr;
}

class CPUDevice : public Device {
public:
    DeviceType type() const override { return DeviceType::CPU; }
    std::unique_ptr<Backend> createBackend() const override {
        return std::make_unique<CPUBackend>();
    }
    std::string name() const override { return "CPU"; }
};

class MetalDevice : public Device {
public:
    DeviceType type() const override { return DeviceType::Metal; }
    std::unique_ptr<Backend> createBackend() const override {
#if NN_ENABLE_METAL
        try {
            return std::make_unique<MetalBackend>();
        } catch (const std::exception& e) {
            std::cerr << "Warning: Failed to create Metal backend: " << e.what() << "\nFalling back to CPU." << std::endl;
            return std::make_unique<CPUBackend>();
        }
#else
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::cerr << "Note: Device::metal() requested but this build was compiled "
                         "without Metal support (NN_ENABLE_METAL=0). Using the CPU backend."
                      << std::endl;
        }
        return std::make_unique<CPUBackend>();
#endif
    }
    std::string name() const override {
#if NN_ENABLE_METAL
        return "Metal";
#else
        return "Metal(CPU fallback)";
#endif
    }
};

Device* Device::cpu() {
    static CPUDevice instance;
    return &instance;
}

Device* Device::metal() {
    static MetalDevice instance;
    return &instance;
}

Device* Device::active() {
    if (!g_activeDevice) {
        g_activeDevice = cpu();
    }
    return g_activeDevice;
}

void Device::setActive(Device* device) {
    g_activeDevice = device;
    g_activeBackend = device->createBackend();
}

Backend* Device::activeBackend() {
    if (!g_activeBackend) {
        // Initialize if not set
        setActive(active());
    }
    return g_activeBackend.get();
}

} // namespace nn
