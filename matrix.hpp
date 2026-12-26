# pragma once

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

class Matrix {
private:
    size_t rows, cols;
    std::vector<double> data;

public:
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

    void print(){
        for(int r = 0; r < rows; ++r){
            for(int c = 0; c < cols; ++c){
                std::cout << (*this)(r,c);          // wywołanie operatora na obiekcie *TEJ* klasy
            }
            std::cout << '\n';
        }
    }

};
