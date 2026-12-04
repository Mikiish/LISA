#include <ggml.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Binary frames use little-endian lengths, opcodes and IEEE 754 FP32 values.
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr std::uint32_t max_frame = 32 * 1024 * 1024;
using Shape = std::vector<std::uint32_t>;
using Bytes = std::vector<char>;

enum class Op : std::uint32_t {
    linear = 1, append, scaled_dot, softmax, weighted_sum, identity,
};

struct Tensor {
    Shape shape;
    std::vector<float> values;
};

void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class Reader {
public:
    explicit Reader(std::span<const char> payload) : remaining_(payload) {}

    std::uint32_t integer() {
        std::uint32_t value = 0;
        const auto bytes = take(sizeof(value));
        std::memcpy(&value, bytes.data(), bytes.size());
        return value;
    }

    Tensor tensor() {
        const auto rank = integer();
        require(rank == 1 || rank == 2, "expected tensor rank 1 or 2");
        Shape shape;
        std::uint64_t count = 1;
        for (std::uint32_t axis = 0; axis < rank; ++axis) {
            const auto dimension = integer();
            require(dimension <= max_frame / sizeof(float), "dimension too large");
            require(dimension > 0 || (rank == 2 && axis == 0),
                    "only matrices may have zero rows");
            shape.push_back(dimension);
            count *= dimension;
        }
        require(count <= max_frame / sizeof(float), "tensor too large");
        const auto bytes = take(count * sizeof(float));
        std::vector<float> values(count);
        if (!bytes.empty()) {
            std::memcpy(values.data(), bytes.data(), bytes.size());
        }
        require(std::ranges::all_of(values, [](float value) { return std::isfinite(value); }),
                "non-finite operand");
        return {std::move(shape), std::move(values)};
    }

    bool empty() const { return remaining_.empty(); }

private:
    std::span<const char> take(std::size_t length) {
        require(length <= remaining_.size(), "truncated request");
        const auto result = remaining_.first(length);
        remaining_ = remaining_.subspan(length);
        return result;
    }

    std::span<const char> remaining_;
};

void write_integer(Bytes &bytes, std::uint32_t integer) {
    const auto *start = reinterpret_cast<const char *>(&integer);
    bytes.insert(bytes.end(), start, start + sizeof(integer));
}

void write_frame(const Bytes &payload) {
    require(payload.size() <= max_frame, "response too large");
    const auto length = static_cast<std::uint32_t>(payload.size());
    std::cout.write(reinterpret_cast<const char *>(&length), sizeof(length));
    std::cout.write(payload.data(), payload.size());
    std::cout.flush();
    require(std::cout.good(), "could not write response");
}

Bytes response(const Tensor &tensor) {
    Bytes payload;
    write_integer(payload, 0);
    write_integer(payload, tensor.shape.size());
    for (const auto dimension : tensor.shape) {
        write_integer(payload, dimension);
    }
    if (!tensor.values.empty()) {
        const auto *start = reinterpret_cast<const char *>(tensor.values.data());
        payload.insert(payload.end(), start, start + tensor.values.size() * sizeof(float));
    }
    return payload;
}

ggml_tensor *to_ggml(ggml_context *context, const Tensor &input) {
    ggml_tensor *tensor = input.shape.size() == 1
        ? ggml_new_tensor_1d(context, GGML_TYPE_F32, input.shape[0])
        : ggml_new_tensor_2d(context, GGML_TYPE_F32, input.shape[1], input.shape[0]);
    std::memcpy(tensor->data, input.values.data(), input.values.size() * sizeof(float));
    return tensor;
}

Tensor compute(Op op, std::vector<Tensor> inputs) {
    require(inputs.size() == (op == Op::softmax || op == Op::identity ? 1 : 2),
            "wrong number of operands");
    auto &first = inputs[0];
    if (op == Op::identity) {
        return std::move(first);
    }
    const Tensor *second = inputs.size() == 2 ? &inputs[1] : nullptr;

    if (op == Op::append) {
        require(first.shape.size() == 2 && second->shape == Shape{first.shape[1]},
                "append expects a matrix and a row of the same width");
        require(first.values.size() + second->values.size() < max_frame / sizeof(float) - 4,
                "append result too large");
        first.values.insert(first.values.end(), second->values.begin(), second->values.end());
        ++first.shape[0];
        return std::move(first);
    }

    Shape output;
    require(first.shape.size() == 1, "expected a vector as first operand");
    if (op == Op::softmax) {
        output = first.shape;
    } else {
        require(second->shape.size() == 2 && second->shape[0] != 0,
                "expected a non-empty matrix as second operand");
        if (op == Op::weighted_sum) {
            require(second->shape[0] == first.shape[0], "weight count differs from row count");
            output = {second->shape[1]};
        } else {
            require(second->shape[1] == first.shape[0], "matrix width differs from vector width");
            output = {second->shape[0]};
        }
    }

    const std::size_t result_elements = output[0];
    const auto second_size = second == nullptr ? 0 : second->values.size();
    const auto scratch_size = op == Op::weighted_sum ? second_size : 0;
    const std::size_t arena_size = ggml_graph_overhead() + 16 * (ggml_tensor_overhead() + 64)
        + sizeof(float) * (first.values.size() + second_size + scratch_size + 2 * result_elements);
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    Context context(ggml_init({arena_size, nullptr, false}), &ggml_free);
    require(context != nullptr, "could not allocate GGML context");

    auto *vector = to_ggml(context.get(), first);
    ggml_tensor *result = nullptr;
    if (op == Op::softmax) {
        result = ggml_soft_max(context.get(), vector);
    } else {
        auto *matrix = to_ggml(context.get(), *second);
        if (op == Op::weighted_sum) {
            matrix = ggml_cont(context.get(), ggml_transpose(context.get(), matrix));
        }
        result = ggml_mul_mat(context.get(), matrix, vector);
        if (op == Op::scaled_dot) {
            const auto scale = 1.0F / std::sqrt(static_cast<float>(first.shape[0]));
            result = ggml_scale(context.get(), result, scale);
        }
    }

    auto *graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, result);
    auto plan = ggml_graph_plan(graph, 1, nullptr);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "GGML computation failed");
    const auto *start = static_cast<const float *>(result->data);
    require(std::all_of(start, start + result_elements, [](float value) {
        return std::isfinite(value);
    }), "non-finite result");
    return {std::move(output), std::vector<float>(start, start + result_elements)};
}

Bytes handle(const Bytes &payload) {
    try {
        Reader reader(payload);
        const auto opcode = reader.integer();
        require(opcode >= static_cast<std::uint32_t>(Op::linear)
             && opcode <= static_cast<std::uint32_t>(Op::identity), "unknown operation");
        const auto arity = reader.integer();
        require(arity == 1 || arity == 2, "wrong number of operands");
        std::vector<Tensor> inputs;
        for (std::uint32_t index = 0; index < arity; ++index) {
            inputs.push_back(reader.tensor());
        }
        require(reader.empty(), "trailing bytes in request");
        return response(compute(static_cast<Op>(opcode), std::move(inputs)));
    } catch (const std::exception &error) {
        Bytes result;
        write_integer(result, 1);
        const std::string message = error.what();
        result.insert(result.end(), message.begin(), message.end());
        return result;
    }
}

} // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        for (;;) {
            std::uint32_t length = 0;
            std::cin.read(reinterpret_cast<char *>(&length), sizeof(length));
            if (std::cin.eof() && std::cin.gcount() == 0) {
                return 0;
            }
            require(std::cin.good() && length >= 8 && length <= max_frame, "invalid frame length");
            Bytes payload(length);
            std::cin.read(payload.data(), payload.size());
            require(std::cin.good(), "truncated frame");
            write_frame(handle(payload));
        }
    } catch (const std::exception &error) {
        std::cerr << "lisa-worker: " << error.what() << '\n';
        return 1;
    }
}
