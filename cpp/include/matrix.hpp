#ifndef MATRIX_HPP
#define MATRIX_HPP

#include <vector>
#include <cstddef>

class Matrix
{
private:
    std::size_t rows;
    std::size_t cols;

    std::vector<double> data;

public:
    Matrix(
        std::size_t rows,
        std::size_t cols
    );

    std::size_t get_rows() const;

    std::size_t get_cols() const;

    std::size_t size() const;

    double& operator()(
        std::size_t row,
        std::size_t col
    );

    const double& operator()(
        std::size_t row,
        std::size_t col
    ) const;

    double* row_data(std::size_t row);

    const double* row_data(
        std::size_t row
    ) const;

    double* raw_data();

    const double* raw_data() const;
};

#endif