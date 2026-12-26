# pragma once

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

class Matrix {
private:
    size_t rows, cols;

public:
    std::vector<double> data;

    Matrix() = default;
    Matrix(size_t r, size_t c, double val = 0.0) :
        rows(r), cols(c), data(r*c, val) {}

    double& operator()(size_t r, size_t c){         // zwraca ref

        if(r >= rows || c >= cols){
            throw std::out_of_range("Wartość nie istnieje, położenie poza zakresem");
        }

        return data[c+r*cols];                      // kolumna + numer wiersza * liczba kolumn
    }

    double operator()(size_t r, size_t c) const {   // do używania z obiektami const

        if(r >= rows || c >= cols){
            throw std::out_of_range("Wartość nie istnieje, położenie poza zakresem");
        }

        return data[c+r*cols];
    }

    static Matrix multiply(const Matrix& A, const Matrix& B){

        if(A.cols != B.rows)
            throw std::invalid_argument("Wymiaty macierzy nie pozwalają na mnożenie");

        Matrix res(A.rows,B.cols);
        for(size_t i = 0; i < A.rows ; ++i){
            for(size_t k = 0; k < A.cols; ++k){
                double A_ik = A(i,k);
                for(size_t j = 0; j < B.cols; ++j){
                    res(i,j) += A_ik * B(k,j);      // suma mnożenia elementów wierz/kolumna
                }                                   // A x B = C, C_ij = SUM( A_ik * B_kj )
            }
        }
        return res;
    }

    Matrix transpose() const {
        Matrix res(cols, rows);

        for(size_t i = 0; i < cols; ++i)
            for (size_t j = 0; j < rows ; ++j)
                res(i,j) = (*this)(j,i);

        return res;
    }

    void addRowVector(const Matrix& rowVec){
        if(rowVec.rows != 1 || rowVec.cols != cols)
            throw std::invalid_argument("Nieprawidłowy wektor");

        for(size_t i = 0; i < cols; ++i)
            for (size_t j = 0; j < rows ; ++j)
                (*this)(i,j) += rowVec(0,j);
    }

    void print(){
        for(size_t r = 0; r < rows; ++r){
            for(size_t c = 0; c < cols; ++c){
                std::cout << (*this)(r,c) << " ";   // wywołanie operatora na obiekcie *TEJ* klasy
            }
            std::cout << '\n';
        }
    }

};
