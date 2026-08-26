#include "singularity/memory/tensor.h"
#include <numeric>
#include <random>
#include <cstring>
#include <iomanip>

namespace singularity {

Tensor::Tensor() : numel_(0), dtype_(DType::FLOAT32), device_(Device::CPU), requires_grad_(false) {}

Tensor::Tensor(std::vector<int64_t> shape, DType dtype, Device device, bool requires_grad)
    : shape_(std::move(shape)), dtype_(dtype), device_(device), requires_grad_(requires_grad) {
    compute_strides();
    allocate_memory();
}

Tensor::~Tensor() {
    if (!is_view_) {
        deallocate_memory();
    }
}

Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_), strides_(other.strides_), numel_(other.numel_),
      dtype_(other.dtype_), device_(other.device_), requires_grad_(other.requires_grad_) {
    allocate_memory();
    if (numel_ > 0 && other.data_) {
        if (device_ == Device::CUDA) {
#ifdef __CUDACC__
            CUDA_CHECK(cudaMemcpy(data_, other.data_, nbytes(), cudaMemcpyDeviceToDevice));
#endif
        } else {
            std::memcpy(data_, other.data_, nbytes());
        }
    }
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        if (!is_view_) deallocate_memory();
        shape_ = other.shape_;
        strides_ = other.strides_;
        numel_ = other.numel_;
        dtype_ = other.dtype_;
        device_ = other.device_;
        requires_grad_ = other.requires_grad_;
        is_view_ = false;
        allocate_memory();
        if (numel_ > 0 && other.data_) {
            if (device_ == Device::CUDA) {
#ifdef __CUDACC__
                CUDA_CHECK(cudaMemcpy(data_, other.data_, nbytes(), cudaMemcpyDeviceToDevice));
#endif
            } else {
                std::memcpy(data_, other.data_, nbytes());
            }
        }
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape_(std::move(other.shape_)), strides_(std::move(other.strides_)),
      numel_(other.numel_), dtype_(other.dtype_), device_(other.device_),
      requires_grad_(other.requires_grad_), data_(other.data_), grad_(other.grad_),
      is_view_(other.is_view_) {
    other.data_ = nullptr;
    other.grad_ = nullptr;
    other.numel_ = 0;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (!is_view_) deallocate_memory();
        shape_ = std::move(other.shape_);
        strides_ = std::move(other.strides_);
        numel_ = other.numel_;
        dtype_ = other.dtype_;
        device_ = other.device_;
        requires_grad_ = other.requires_grad_;
        data_ = other.data_;
        grad_ = other.grad_;
        is_view_ = other.is_view_;
        other.data_ = nullptr;
        other.grad_ = nullptr;
        other.numel_ = 0;
    }
    return *this;
}

int64_t Tensor::size(int64_t dim_idx) const {
    if (dim_idx < 0) dim_idx += dim();
    if (dim_idx < 0 || dim_idx >= dim()) {
        throw std::out_of_range("Dimension out of range in Tensor::size()");
    }
    return shape_[dim_idx];
}

void Tensor::compute_strides() {
    strides_.resize(shape_.size());
    int64_t stride = 1;
    numel_ = 1;
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        strides_[i] = stride;
        stride *= shape_[i];
        numel_ *= shape_[i];
    }
}

void Tensor::allocate_memory() {
    if (numel_ <= 0) return;
    size_t bytes = nbytes();
    data_ = MemoryPool::instance().allocate(bytes, device_);
    if (requires_grad_) {
        grad_ = MemoryPool::instance().allocate(bytes, device_);
        zero_grad();
    }
}

void Tensor::deallocate_memory() {
    if (data_) {
        MemoryPool::instance().free(data_, device_);
        data_ = nullptr;
    }
    if (grad_) {
        MemoryPool::instance().free(grad_, device_);
        grad_ = nullptr;
    }
}

Tensor Tensor::zeros(std::vector<int64_t> shape, DType dtype, Device device, bool requires_grad) {
    Tensor t(std::move(shape), dtype, device, requires_grad);
    t.fill_(0.0f);
    return t;
}

Tensor Tensor::ones(std::vector<int64_t> shape, DType dtype, Device device, bool requires_grad) {
    Tensor t(std::move(shape), dtype, device, requires_grad);
    t.fill_(1.0f);
    return t;
}

Tensor Tensor::randn(std::vector<int64_t> shape, float mean, float std, DType dtype, Device device, bool requires_grad) {
    Tensor t(std::move(shape), dtype, Device::CPU, requires_grad);
    std::mt19937 gen(42);
    std::normal_distribution<float> dis(mean, std);
    float* ptr = t.data_ptr<float>();
    for (int64_t i = 0; i < t.numel(); ++i) {
        ptr[i] = dis(gen);
    }
    if (device == Device::CUDA) {
        return t.to(Device::CUDA);
    }
    return t;
}

Tensor Tensor::to(Device target_device) const {
    if (target_device == device_) return *this;

    Tensor result(shape_, dtype_, target_device, requires_grad_);
    if (device_ == Device::CPU && target_device == Device::CUDA) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(result.data_, data_, nbytes(), cudaMemcpyHostToDevice));
#else
        std::memcpy(result.data_, data_, nbytes());
#endif
    } else if (device_ == Device::CUDA && target_device == Device::CPU) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(result.data_, data_, nbytes(), cudaMemcpyDeviceToHost));
#else
        std::memcpy(result.data_, data_, nbytes());
#endif
    }
    return result;
}

Tensor Tensor::from_blob(void* data, std::vector<int64_t> shape, DType dtype, Device device) {
    Tensor t;
    t.shape_ = std::move(shape);
    t.compute_strides();
    t.dtype_ = dtype;
    t.device_ = device;
    t.requires_grad_ = false;
    t.data_ = data;
    t.grad_ = nullptr;
    t.is_view_ = true;
    return t;
}

Tensor Tensor::clone() const {
    Tensor result(shape_, dtype_, device_, requires_grad_);
    if (numel_ > 0 && data_) {
        if (device_ == Device::CUDA) {
#ifdef __CUDACC__
            CUDA_CHECK(cudaMemcpy(result.data_, data_, nbytes(), cudaMemcpyDeviceToDevice));
            if (requires_grad_ && grad_ && result.grad_) {
                CUDA_CHECK(cudaMemcpy(result.grad_, grad_, nbytes(), cudaMemcpyDeviceToDevice));
            }
#endif
        } else {
            std::memcpy(result.data_, data_, nbytes());
            if (requires_grad_ && grad_ && result.grad_) {
                std::memcpy(result.grad_, grad_, nbytes());
            }
        }
    }
    return result;
}

Tensor Tensor::view(std::vector<int64_t> new_shape) const {
    int64_t new_numel = 1;
    for (auto s : new_shape) new_numel *= s;
    if (new_numel != numel_) {
        throw std::runtime_error("Invalid shape in Tensor::view(): total elements must match");
    }
    Tensor t;
    t.shape_ = std::move(new_shape);
    t.compute_strides();
    t.dtype_ = dtype_;
    t.device_ = device_;
    t.requires_grad_ = requires_grad_;
    t.data_ = data_;
    t.grad_ = grad_;
    t.is_view_ = true;
    return t;
}

Tensor Tensor::grad_view() const {
    if (!grad_) {
        throw std::runtime_error("Tensor::grad_view() called on tensor without grad buffer");
    }
    Tensor t;
    t.shape_ = shape_;
    t.compute_strides();
    t.dtype_ = dtype_;
    t.device_ = device_;
    t.requires_grad_ = false;
    t.data_ = grad_;
    t.grad_ = nullptr;
    t.is_view_ = true;
    return t;
}

Tensor Tensor::reshape(std::vector<int64_t> new_shape) const {
    return view(std::move(new_shape));
}

void Tensor::zero_grad() {
    if (!grad_ || numel_ <= 0) return;
    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemset(grad_, 0, nbytes()));
#endif
    } else {
        std::memset(grad_, 0, nbytes());
    }
}

void Tensor::fill_(float val) {
    if (numel_ <= 0 || !data_) return;
    if (device_ == Device::CPU) {
        float* ptr = data_ptr<float>();
        std::fill_n(ptr, numel_, val);
    } else {
#ifdef __CUDACC__
        if (val == 0.0f) {
            CUDA_CHECK(cudaMemset(data_, 0, nbytes()));
        } else {
            std::vector<float> host_vec(numel_, val);
            CUDA_CHECK(cudaMemcpy(data_, host_vec.data(), nbytes(), cudaMemcpyHostToDevice));
        }
#endif
    }
}

void Tensor::copy_from_host(const void* host_ptr, size_t bytes) {
    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(data_, host_ptr, bytes, cudaMemcpyHostToDevice));
#endif
    } else {
        std::memcpy(data_, host_ptr, bytes);
    }
}

void Tensor::copy_to_host(void* host_ptr, size_t bytes) const {
    if (device_ == Device::CUDA) {
#ifdef __CUDACC__
        CUDA_CHECK(cudaMemcpy(host_ptr, data_, bytes, cudaMemcpyDeviceToHost));
#endif
    } else {
        std::memcpy(host_ptr, data_, bytes);
    }
}

std::string Tensor::shape_string() const {
    std::string s = "[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        s += std::to_string(shape_[i]);
        if (i + 1 < shape_.size()) s += ", ";
    }
    s += "]";
    return s;
}

void Tensor::print(const std::string& name, int max_elements) const {
    Tensor host_t = to(Device::CPU);
    const float* ptr = host_t.data_ptr<float>();
    std::cout << "Tensor " << (name.empty() ? "" : ("'" + name + "' "))
              << "shape=" << shape_string() << " dtype=" << dtype_to_string(dtype_)
              << " device=" << (device_ == Device::CUDA ? "cuda" : "cpu") << " values: [";
    int64_t count = std::min<int64_t>(numel_, max_elements);
    for (int64_t i = 0; i < count; ++i) {
        std::cout << std::fixed << std::setprecision(4) << ptr[i];
        if (i + 1 < count) std::cout << ", ";
    }
    if (numel_ > max_elements) std::cout << ", ... (" << (numel_ - max_elements) << " more)";
    std::cout << "]\n";
}

} // namespace singularity
