#include <ggml.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
    rms_norm, concat, add, mul, silu,
};

enum class KvOp : std::uint32_t {
    init = 32, append, export_view, scaled_dot, weighted_sum, free,
};

constexpr double rms_epsilon = 1e-5;
constexpr double f32_overflow_midpoint = 0x1.ffffffp127;

struct Tensor {
    Shape shape;
    std::vector<float> values;
};

struct TensorView {
    const Shape &shape;
    std::span<const float> values;
    bool resident = false;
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

Bytes response(const Shape &shape, std::span<const float> values) {
    Bytes payload;
    payload.reserve((2 + shape.size()) * sizeof(std::uint32_t) + values.size_bytes());
    write_integer(payload, 0);
    write_integer(payload, shape.size());
    for (const auto dimension : shape) {
        write_integer(payload, dimension);
    }
    if (!values.empty()) {
        const auto *start = reinterpret_cast<const char *>(values.data());
        payload.insert(payload.end(), start, start + values.size_bytes());
    }
    return payload;
}

ggml_tensor *to_ggml(ggml_context *context, const TensorView &input) {
    if (input.resident) {
        ggml_set_no_alloc(context, true);
    }
    ggml_tensor *tensor = input.shape.size() == 1
        ? ggml_new_tensor_1d(context, GGML_TYPE_F32, input.shape[0])
        : ggml_new_tensor_2d(context, GGML_TYPE_F32, input.shape[1], input.shape[0]);
    if (input.resident) {
        // GGML's input data pointer is mutable, but the resident matrix is only
        // ever a source for the synchronous attention graph.
        tensor->data = const_cast<float *>(input.values.data());
        ggml_set_no_alloc(context, false);
    } else {
        std::memcpy(tensor->data, input.values.data(), input.values.size_bytes());
    }
    return tensor;
}

bool rms_norm_needs_wide_intermediates(const Tensor &input) {
    float largest = 0.0F;
    for (const auto value : input.values) {
        largest = std::max(largest, std::abs(value));
    }
    if (static_cast<double>(largest) * largest > std::numeric_limits<float>::max()) {
        return true;
    }
    // Bound the divisor to detect normalized components near the subnormal range.
    // The following multiplication by the gain can make these components significant.
    const auto divisor_bound = std::max(1.0F, 2.0F * largest);
    const auto cutoff = std::numeric_limits<float>::min() * divisor_bound;
    return std::ranges::any_of(input.values, [cutoff](float value) {
        return value != 0.0F && std::abs(value) < cutoff;
    });
}

Tensor rms_norm_wide(Tensor input, const TensorView &gain) {
    double sum_squares = 0.0;
    for (const auto value : input.values) {
        sum_squares += static_cast<double>(value) * value;
    }
    const auto divisor = std::sqrt(sum_squares / input.values.size() + rms_epsilon);
    for (std::size_t i = 0; i < input.values.size(); ++i) {
        const auto value = static_cast<double>(input.values[i]) / divisor * gain.values[i];
        require(std::abs(value) < f32_overflow_midpoint, "non-finite result");
        input.values[i] = static_cast<float>(value);
    }
    return input;
}

Tensor compute(Op op, Tensor first, const TensorView *second = nullptr) {
    if (op == Op::identity) {
        return first;
    }

    if (op == Op::append) {
        require(first.shape.size() == 2 && second->shape == Shape{first.shape[1]},
                "append expects a matrix and a row of the same width");
        require(first.values.size() + second->values.size() < max_frame / sizeof(float) - 4,
                "append result too large");
        first.values.insert(first.values.end(), second->values.begin(), second->values.end());
        ++first.shape[0];
        return first;
    }

    Shape output = first.shape;
    switch (op) {
    case Op::add:
    case Op::mul:
        require(first.shape == second->shape, "elementwise operands must have identical shapes");
        break;
    case Op::concat:
        require(first.shape.size() == 1 && second->shape.size() == 1, "concat expects two vectors");
        output[0] += second->shape[0];
        break;
    case Op::rms_norm:
        require(first.shape.size() == 1 && second->shape == first.shape,
                "rms_norm expects two vectors of the same length");
        if (rms_norm_needs_wide_intermediates(first)) {
            return rms_norm_wide(std::move(first), *second);
        }
        break;
    case Op::silu:
    case Op::softmax:
        require(first.shape.size() == 1, "expected a vector as first operand");
        break;
    case Op::linear:
    case Op::scaled_dot:
    case Op::weighted_sum:
        require(first.shape.size() == 1, "expected a vector as first operand");
        require(second->shape.size() == 2 && second->shape[0] != 0,
                "expected a non-empty matrix as second operand");
        if (op == Op::weighted_sum) {
            require(second->shape[0] == first.shape[0], "weight count differs from row count");
            output = {second->shape[1]};
        } else {
            require(second->shape[1] == first.shape[0], "matrix width differs from vector width");
            output = {second->shape[0]};
        }
        break;
    case Op::identity:
    case Op::append:
        throw std::logic_error("operation should have returned before GGML");
    }

    const std::size_t result_elements = static_cast<std::size_t>(output[0])
        * (output.size() == 2 ? output[1] : 1);
    if (result_elements == 0) {
        return {std::move(output), {}};
    }
    const auto response_overhead = (2 + output.size()) * sizeof(std::uint32_t);
    require(result_elements <= (max_frame - response_overhead) / sizeof(float), "result too large");
    const auto second_size = second == nullptr ? 0 : second->values.size();
    const auto copied_second_size = second != nullptr && second->resident ? 0 : second_size;
    const auto scratch_size = op == Op::weighted_sum ? second_size : 0;
    const auto intermediate_size = op == Op::scaled_dot || op == Op::rms_norm ? result_elements : 0;
    const std::size_t arena_size = ggml_graph_overhead() + 16 * (ggml_tensor_overhead() + 64)
        + sizeof(float) * (first.values.size() + copied_second_size + scratch_size
                           + result_elements + intermediate_size);
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    Context context(ggml_init({arena_size, nullptr, false}), &ggml_free);
    require(context != nullptr, "could not allocate GGML context");

    auto *lhs = to_ggml(context.get(), {first.shape, first.values});
    auto *rhs = second == nullptr ? nullptr : to_ggml(context.get(), *second);
    ggml_tensor *result = nullptr;
    switch (op) {
    case Op::add:
        result = ggml_add(context.get(), lhs, rhs);
        break;
    case Op::mul:
        result = ggml_mul(context.get(), lhs, rhs);
        break;
    case Op::concat:
        result = ggml_concat(context.get(), lhs, rhs, 0);
        break;
    case Op::rms_norm:
        result = ggml_mul(context.get(), ggml_rms_norm(context.get(), lhs, rms_epsilon), rhs);
        break;
    case Op::silu:
        result = ggml_silu(context.get(), lhs);
        break;
    case Op::softmax:
        result = ggml_soft_max(context.get(), lhs);
        break;
    case Op::linear:
    case Op::scaled_dot:
    case Op::weighted_sum:
        if (op == Op::weighted_sum) {
            rhs = ggml_cont(context.get(), ggml_transpose(context.get(), rhs));
        }
        result = ggml_mul_mat(context.get(), rhs, lhs);
        if (op == Op::scaled_dot) {
            const auto scale = 1.0F / std::sqrt(static_cast<float>(first.shape[0]));
            result = ggml_scale(context.get(), result, scale);
        }
        break;
    case Op::identity:
    case Op::append:
        throw std::logic_error("operation should have returned before GGML");
    }

    auto *graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, result);
    auto plan = ggml_graph_plan(graph, 1, nullptr);
    std::vector<std::uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "GGML computation failed");
    auto *start = static_cast<float *>(result->data);
    if (op == Op::silu) {
        for (std::size_t i = 0; i < result_elements; ++i) {
            const double value = first.values[i];
            // Avoid overflow in exp(-x) and retain the representable negative tail.
            if (value < -80.0) {
                const auto exp_x = std::exp(value);
                start[i] = static_cast<float>(value * exp_x / (1.0 + exp_x));
            }
        }
    }
    if (!std::all_of(start, start + result_elements, [](float value) { return std::isfinite(value); })) {
        // A rounded normalization factor can overflow when the true result is finite.
        if (op == Op::rms_norm) {
            return rms_norm_wide(std::move(first), *second);
        }
        throw std::runtime_error("non-finite result");
    }
    return {std::move(output), std::vector<float>(start, start + result_elements)};
}

enum class KvKind : std::uint32_t { key, value };

using KvName = std::array<std::uint32_t, 3>;

struct KvView {
    std::uint32_t session;
    KvName name;  // run, head, kind
    std::uint32_t length;
    std::uint32_t width;
    std::uint32_t generation;
};

struct KvCache {
    std::uint32_t width;
    std::uint32_t generation;
    std::vector<float> values;
};

Bytes kv_ack(const KvView &view, std::uint32_t length) {
    Bytes payload;
    write_integer(payload, 0);
    write_integer(payload, length);
    write_integer(payload, view.width);
    write_integer(payload, view.generation);
    return payload;
}

class KvState {
public:
    Bytes handle(KvOp op, Reader &reader) {
        const KvView view{reader.integer(), {reader.integer(), reader.integer(), reader.integer()},
                          reader.integer(), reader.integer(), reader.integer()};
        const auto kind = view.name.back();
        require(kind <= static_cast<std::uint32_t>(KvKind::value), "unknown KV kind");
        require(view.width > 0 && view.width <= max_frame / sizeof(float), "invalid KV width");
        require(!session_ || view.session == *session_, "KV session differs from worker session");
        const bool takes_vector = op == KvOp::append || op == KvOp::scaled_dot || op == KvOp::weighted_sum;
        Tensor vector;
        if (takes_vector) {
            vector = reader.tensor();
        }
        require(reader.empty(), "trailing bytes in request");

        if (op == KvOp::init) {
            require(view.length == 0, "initial KV length must be zero");
            require(view.generation > latest_generation_, "stale KV creation generation");
            auto result = kv_ack(view, 0);
            const auto inserted = caches_.try_emplace(view.name, KvCache{view.width, view.generation, {}});
            require(inserted.second, "KV cache already exists");
            session_ = view.session;
            latest_generation_ = view.generation;
            return result;
        }

        const auto entry = caches_.find(view.name);
        require(entry != caches_.end(), "unknown KV cache");
        auto &cache = entry->second;
        require(view.generation == cache.generation, "stale KV view generation");
        require(view.width == cache.width, "KV width differs from cache width");
        const auto rows = cache.values.size() / cache.width;
        require(view.length <= rows, "KV view length exceeds stored rows");

        if (op == KvOp::append) {
            require(view.length == rows, "KV append requires the latest view");
            require(vector.shape == Shape{cache.width}, "KV append expects a row of the cache width");
            // Every view can be exported in a single frame, including its tensor header.
            constexpr auto max_elements = (max_frame - 4 * sizeof(std::uint32_t)) / sizeof(float);
            require(cache.values.size() + vector.values.size() <= max_elements, "KV cache too large");
            auto result = kv_ack(view, view.length + 1);
            cache.values.insert(cache.values.end(), vector.values.begin(), vector.values.end());
            return result;
        }

        if (op == KvOp::free) {
            require(view.length == rows, "KV free requires the latest view");
            auto result = kv_ack(view, view.length);
            caches_.erase(entry);
            return result;
        }

        const Shape shape{view.length, cache.width};
        const auto count = static_cast<std::size_t>(view.length) * cache.width;
        const auto prefix = std::span<const float>(cache.values).first(count);
        if (op == KvOp::export_view) {
            return response(shape, prefix);
        }
        const bool is_dot = op == KvOp::scaled_dot;
        const auto expected_kind = is_dot ? KvKind::key : KvKind::value;
        require(kind == static_cast<std::uint32_t>(expected_kind), "KV kind differs from operation kind");
        const TensorView matrix{shape, prefix, true};
        const auto result = compute(is_dot ? Op::scaled_dot : Op::weighted_sum, std::move(vector), &matrix);
        return response(result.shape, result.values);
    }

private:
    std::optional<std::uint32_t> session_;
    std::uint32_t latest_generation_ = 0;
    std::map<KvName, KvCache> caches_;
};

Bytes handle(const Bytes &payload, KvState &kv) {
    try {
        Reader reader(payload);
        const auto opcode = reader.integer();
        if (opcode >= static_cast<std::uint32_t>(KvOp::init)
            && opcode <= static_cast<std::uint32_t>(KvOp::free)) {
            return kv.handle(static_cast<KvOp>(opcode), reader);
        }
        require(opcode >= static_cast<std::uint32_t>(Op::linear)
             && opcode <= static_cast<std::uint32_t>(Op::silu), "unknown operation");
        const auto op = static_cast<Op>(opcode);
        const auto arity = reader.integer();
        const auto expected_arity = op == Op::softmax || op == Op::identity || op == Op::silu ? 1U : 2U;
        require(arity == expected_arity, "wrong number of operands");
        auto first = reader.tensor();
        Tensor second;
        if (arity == 2) {
            second = reader.tensor();
        }
        require(reader.empty(), "trailing bytes in request");
        const TensorView second_view{second.shape, second.values};
        const auto result = compute(op, std::move(first), arity == 2 ? &second_view : nullptr);
        return response(result.shape, result.values);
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
        KvState kv;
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
            write_frame(handle(payload, kv));
        }
    } catch (const std::exception &error) {
        std::cerr << "lisa-worker: " << error.what() << '\n';
        return 1;
    }
}
