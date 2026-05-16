#include "matlib.hh"
#include <iostream>

int main() {
    matlib::device::Matrix<float> A{2,3};
    matlib::device::Matrix<float> B{3,2};
    A(0,0) = 1;
    A(0,1) = 2;
    A(0,2) = 3;
    A(1,0) = 4;
    A(1,1) = 5;
    A(1,2) = 6;
    
    B(0,0) = 9;
    B(1,0) = 8;
    B(2,0) = 7;
    B(0,1) = 6;
    B(1,1) = 5;
    B(2,1) = 4;

    B(matlib::All, 0).copy_from(A(0, matlib::All).transpose());
    
    matlib::host::Matrix<float> C{2,2};
    C = (A*B).toHost();
    C.print();

    std::cout<<"\n---===---\n";
    (matlib::device::DotProduct(A,A)).print();
}