#pragma once
#include "matrix_base.hh"

namespace matlib::host {

template<typename Derived, typename T>
template<bool IsConst>
class MatrixBase<Derived,T>::Iterator {
public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using pointer = std::conditional_t<IsConst, const T*, T*>;
    using reference = std::conditional_t<IsConst, const T&, T&>;
    using parent_t = std::conditional_t<IsConst, const MatrixBase*, MatrixBase*>;

private:
    pointer ptr_;
    parent_t parent_; // Pointer to the MatrixBase that created this
    
    // Odometer state
    Shape coords_;
    std::size_t count_;

public:
    Iterator(pointer ptr, parent_t parent, bool is_end = false)
    : ptr_(ptr), 
        parent_(parent), 
        count_(is_end ? parent->size() : 0) 
    {
        // Only initialize odometer if it's a non-contiguous view AND not the end iterator
        if (!parent_->is_contiguous() && !is_end) {
            coords_.resize(parent_->dim().size(), 0); 
            // std::vector is initialized to 0 by default, 
            // but we can be explicit:
            std::fill(coords_.begin(), coords_.end(), 0);
            std::cout<<"not contiguous!\n";
        }
    }

    // Reuse the same object and vector allocation
    void restart() {
        ptr_ = parent_->data().data();
        count_ = 0;
        if (!coords_.empty()) {
            std::fill(coords_.begin(), coords_.end(), 0);
        }
    }

    reference operator*() const { return *ptr_; }
    pointer operator->() const { return ptr_; }

    Iterator& operator++() {
        count_++;
        if (count_ >= parent_->size()) return *this;

        // Optimization: If contiguous, just act like a pointer
        if (parent_->is_contiguous()) {
            ptr_++;
            return *this;
        }

        // Odometer Logic for Column-Major (x, y, z)
        for (std::size_t d = 0; d < parent_->dim().size(); ++d) {
            if (++coords_[d] < parent_->dim(d)) {
                ptr_ += parent_->stride()[d];
                return *this;
            }
            ptr_ -= (coords_[d] - 1) * parent_->stride()[d];
            coords_[d] = 0;
        }
        return *this;
    }

    [[deprecated("Matrix Iterator effeciency warning: it++ leads to a SLOW copy process, use ++it instead.")]]
    Iterator operator++(int) {
        Iterator tmp = *this;
        ++(*this);
        return tmp;
    }

    bool operator==(const Iterator& other) const { return count_ == other.count_; }
    bool operator!=(const Iterator& other) const { return count_ != other.count_; }
};
    
};