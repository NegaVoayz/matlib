#pragma once

#include <vector>
#include <numeric>
#include <random>

namespace matlib {

    using Shape = std::vector<std::size_t>;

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