#include "nn/Core/Device.hpp"
#include "nn/Compute/CPUBackend.hpp"
#include "nn/Compute/MetalBackend.hpp"
#include <stdexcept>
#include <iostream>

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
        try {
            return std::make_unique<MetalBackend>();
        } catch (const std::exception& e) {
            std::cerr << "Warning: Failed to create Metal backend: " << e.what() << "\nFalling back to CPU." << std::endl;
            return std::make_unique<CPUBackend>();
        }
    }
    std::string name() const override { return "Metal"; }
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
