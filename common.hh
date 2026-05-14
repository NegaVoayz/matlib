#pragma once

#include <vector>
#include <numeric>
#include <random>

namespace matlib {

    using Shape = std::vector<std::size_t>;

    size_t flatten(const Shape& shape) {
        return std::accumulate(shape.begin(), shape.end(), Shape::value_type(1), std::multiplies<Shape::value_type>());
    }

    struct Range {
        std::size_t start;
        std::size_t end;
    };

    struct AllType {};
    inline constexpr AllType All;

    namespace internal {
        
        std::random_device _rd{};
        std::mt19937 _gen(_rd());
        
    };
    
};