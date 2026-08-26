#pragma once

#include "singularity/types.h"
#include "singularity/memory/memory_pool.h"
#include <vector>
#include <memory>
#include <string>
#include <initializer_list>
#include <iostream>

namespace singularity {

class Tensor {
public:
    Tensor();
    Tensor(std::vector<int64_t> shape, DType dtype = DType::FLOAT32, Device device = Device::CUDA, bool requires_grad = false);
    ~Tensor();

    // Copy and Move semantics
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    // Factory methods
    static Tensor zeros(std::vector<int64_t> shape, DType dtype = DType::FLOAT32, Device device = Device::CUDA, bool requires_grad = false);
    static Tensor ones(std::vector<int64_t> shape, DType dtype = DType::FLOAT32, Device device = Device::CUDA, bool requires_grad = false);
    static Tensor randn(std::vector<int64_t> shape, float mean = 0.0f, float std = 0.02f, DType dtype = DType::FLOAT32, Device device = Device::CUDA, bool requires_grad = false);
    static Tensor from_blob(void* data, std::vector<int64_t> shape, DType dtype = DType::FLOAT32, Device device = Device::CPU);

    // Shapes and Strides
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& strides() const { return strides_; }
    int64_t dim() const { return static_cast<int64_t>(shape_.size()); }
    int64_t size(int64_t dim_idx) const;
    int64_t numel() const { return numel_; }
    size_t nbytes() const { return numel_ * dtype_size(dtype_); }
    DType dtype() const { return dtype_; }
    Device device() const { return device_; }
    bool requires_grad() const { return requires_grad_; }

    // Memory pointers
    void* raw_data() const { return data_; }
    void* raw_grad() const { return grad_; }

    template <typename T>
    T* data_ptr() { return static_cast<T*>(data_); }

    template <typename T>
    const T* data_ptr() const { return static_cast<const T*>(data_); }

    template <typename T>
    T* grad_ptr() { return static_cast<T*>(grad_); }

    template <typename T>
    const T* grad_ptr() const { return static_cast<const T*>(grad_); }

    // Operations
    Tensor to(Device target_device) const;
    Tensor clone() const;
    Tensor view(std::vector<int64_t> new_shape) const;
    Tensor reshape(std::vector<int64_t> new_shape) const;
    Tensor grad_view() const;

    void zero_grad();
    void fill_(float val);
    void copy_from_host(const void* host_ptr, size_t bytes);
    void copy_to_host(void* host_ptr, size_t bytes) const;

    // Debugging / Inspection
    void print(const std::string& name = "", int max_elements = 16) const;
    std::string shape_string() const;

private:
    void compute_strides();
    void allocate_memory();
    void deallocate_memory();

    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t numel_ = 0;
    DType dtype_ = DType::FLOAT32;
    Device device_ = Device::CUDA;
    bool requires_grad_ = false;

    void* data_ = nullptr;
    void* grad_ = nullptr;
    bool is_view_ = false;
};

} // namespace singularity
