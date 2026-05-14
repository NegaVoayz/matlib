#pragma once

#include <iostream>
#include <string>

namespace matlib {

[[noreturn]] void error(const std::string& message) {
    std::cerr << "\033[31m[ERROR]\033[0m " << message << std::endl;
    std::terminate();
}

void check(bool assertion, const std::string& message) {
    if (!assertion) error(message);
}
    
};