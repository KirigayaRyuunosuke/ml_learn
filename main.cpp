# include "matrix.hpp"

int main(){

    std::cout << "A:\n";
    Matrix A(2,3);
    A.data = {1,2,3,4,5,6};
    A.print();

    std::cout << "B:\n";
    Matrix B(3,2);
    B.data = {7,8,9,10,11,12};
    B.print();

    Matrix bias(1,2);
    bias.data = {1,-4};

    std::cout << "Test mnożenia:\n";
    Matrix M;
    M = M.multiply(A, B);
    M.print();

    M.addRowVector(bias);
    M.print();

    Matrix T;
    T = A.transpose();
    T.print();

}
