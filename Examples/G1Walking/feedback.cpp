// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace mlx::core;
using HostArray = nb::ndarray<nb::numpy, const float, nb::c_contig, nb::device::cpu>;

// One immutable slice per control. The policy can read an earlier state or
// adjoint even after the Steel worker has advanced to the next control.
struct Slots {
    std::vector<size_t> shape;
    size_t bytes = sizeof(float);
    NS::SharedPtr<MTL::Buffer> buffer;

    Slots(MTL::Device* gpu, const Shape& dims, int count) {
        for (int d : dims) {
            if (d <= 0 || bytes > gpu->maxBufferLength() / size_t(d))
                throw std::invalid_argument("invalid exchange dimensions");
            shape.push_back(d);
            bytes *= d;
        }
        if (bytes > gpu->maxBufferLength() / count)
            throw std::invalid_argument("exchange exceeds Metal buffer limit");
        buffer = NS::TransferPtr(gpu->newBuffer(bytes * count, MTL::ResourceStorageModeShared));
        if (!buffer) throw std::bad_alloc();
    }
    char* at(int i) const { return static_cast<char*>(buffer->contents()) + i * bytes; }
};

struct Exchange {
    int count;
    Shape inputShape;
    std::vector<Shape> outputShapes;
    std::atomic<bool> cancelled{false};
    Slots input;
    std::vector<Slots> outputs;
    NS::SharedPtr<MTL::SharedEvent> inputReady, outputReady;
    MTL::ComputePipelineState* copy;

    static int checked(int n) {
        if (n <= 0) throw std::invalid_argument("expected at least one control");
        return n;
    }
    Exchange(int n, const std::vector<int>& in, const std::vector<std::vector<int>>& out)
        : count(checked(n)), inputShape(in.begin(), in.end()),
          input(metal::device(Device::gpu).mtl_device(), inputShape, count) {
        auto& dev = metal::device(Device::gpu);
        auto* gpu = dev.mtl_device();
        if (out.empty()) throw std::invalid_argument("expected at least one output");
        for (const auto& dims : out) {
            outputShapes.emplace_back(dims.begin(), dims.end());
            outputs.emplace_back(gpu, outputShapes.back(), count);
        }
        inputReady = NS::TransferPtr(gpu->newSharedEvent());
        outputReady = NS::TransferPtr(gpu->newSharedEvent());
        if (!inputReady || !outputReady) throw std::bad_alloc();
        auto* lib = dev.get_library("g1_feedback_copy", [] { return std::string(R"(
#include <metal_stdlib>
using namespace metal;
kernel void g1_feedback_copy(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) { dst[i] = src[i]; }
)"); });
        copy = dev.get_kernel("g1_feedback_copy", lib);
    }
    void check(int i) const {
        if (i < 0 || i >= count) throw std::out_of_range("control outside exchange");
    }
    void cancel() {
        cancelled = true;
        inputReady->setSignaledValue(uint64_t(count) + 1);
        outputReady->setSignaledValue(uint64_t(count) + 1);
    }
    void publish(int i, const std::vector<HostArray>& values) {
        check(i);
        if (values.size() != outputs.size()) throw std::invalid_argument("incorrect number of outputs");
        for (size_t j = 0; j < outputs.size(); ++j) {
            const auto& data = values[j];
            const auto& slot = outputs[j];
            if (data.ndim() != slot.shape.size() || !std::equal(slot.shape.begin(), slot.shape.end(), data.shape_ptr()))
                throw std::invalid_argument("incorrect exchange output shape");
            std::memcpy(slot.at(i), data.data(), slot.bytes);
        }
        if (!cancelled) outputReady->setSignaledValue(i + 1);
    }
};

class ExchangeStep : public Primitive {
    std::shared_ptr<Exchange> owner;
    int i;
public:
    ExchangeStep(Stream s, std::shared_ptr<Exchange> owner, int i) : Primitive(s), owner(std::move(owner)), i(i) {}
    const char* name() const override { return "G1SteelExchange"; }
    void eval_cpu(const std::vector<array>&, std::vector<array>&) override {
        throw std::runtime_error("Steel feedback requires Metal");
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& out) override {
        auto& f = *owner;
        auto& enc = metal::get_command_encoder(stream());
        const auto& arg = inputs.at(0);
        enc.set_compute_pipeline_state(f.copy);
        enc.set_input_array(arg, 0);
        enc.set_buffer(f.input.buffer.get(), 1, i * f.input.bytes);
        enc.dispatch_threads(MTL::Size(arg.size(),1,1), MTL::Size(128,1,1));
        enc.end_encoding(true);
        auto* command = enc.get_command_buffer();
        command->encodeSignalEvent(f.inputReady.get(), i + 1);
        command->encodeWait(f.outputReady.get(), i + 1);
        for (size_t j = 0; j < out.size(); ++j) {
            auto& value = out[j];
            value.set_data(allocator::malloc(value.nbytes()));
            enc.set_compute_pipeline_state(f.copy);
            enc.set_buffer(f.outputs[j].buffer.get(), 0, i * f.outputs[j].bytes);
            enc.set_output_array(value, 1);
            enc.dispatch_threads(MTL::Size(value.size(),1,1), MTL::Size(128,1,1));
        }
    }
};

NB_MODULE(steel_walk_feedback, m) {
    nb::class_<Exchange>(m, "Exchange")
        .def(nb::init<int, const std::vector<int>&, const std::vector<std::vector<int>>&>())
        .def("step", [](std::shared_ptr<Exchange> f, const array& arg, int i) {
            f->check(i);
            if (arg.dtype() != float32 || arg.shape() != f->inputShape)
                throw std::invalid_argument("incorrect exchange input shape or dtype");
            auto op = std::make_shared<ExchangeStep>(default_stream(Device::gpu), f, i);
            return array::make_arrays(f->outputShapes, std::vector<Dtype>(f->outputs.size(), float32), op, {contiguous(arg)});
        })
        .def("receive", [](std::shared_ptr<Exchange> f, int i) {
            f->check(i);
            {
                nb::gil_scoped_release release;
                if (!f->inputReady->waitUntilSignaledValue(i + 1, 30000))
                    throw std::runtime_error("timed out waiting for the MLX input");
            }
            if (f->cancelled) throw std::runtime_error("Steel exchange cancelled");
            const auto& in = f->input;
            return HostArray(in.at(i), in.shape.size(), in.shape.data(), nb::cast(f));
        })
        .def("publish", &Exchange::publish)
        .def("cancel", &Exchange::cancel);
}
