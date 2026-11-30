#include "matrix.hpp"
#include <stdexcept>
#include <limits>

Matrix::Matrix(
    std::size_t rows,
    std::size_t cols
)
    : rows(rows),
      cols(cols)
{
    if (rows == 0 || cols == 0)
    {
        throw std::invalid_argument(
            "Invalid matrix dimensions"
        );
    }

    if (rows >
        std::numeric_limits<std::size_t>::max() / cols)
    {
        throw std::overflow_error(
            "Matrix size overflow"
        );
    }

    data.resize(rows * cols, 0.0);
}


std::size_t Matrix::get_rows() const
{
    return rows;
}


std::size_t Matrix::get_cols() const
{
    return cols;
}


std::size_t Matrix::size() const
{
    return data.size();
}


double& Matrix::operator()(
    std::size_t row,
    std::size_t col
)
{
    if (row >= rows || col >= cols)
    {
        throw std::out_of_range(
            "Matrix index out of range"
        );
    }

    return data[row * cols + col];
}


const double& Matrix::operator()(
    std::size_t row,
    std::size_t col
) const
{
    if (row >= rows || col >= cols)
    {
        throw std::out_of_range(
            "Matrix index out of range"
        );
    }

    return data[row * cols + col];
}


double* Matrix::row_data(
    std::size_t row
)
{
    if (row >= rows)
    {
        throw std::out_of_range(
            "Invalid row index"
        );
    }

    return data.data() + row * cols;
}


const double* Matrix::row_data(
    std::size_t row
) const
{
    if (row >= rows)
    {
        throw std::out_of_range(
            "Invalid row index"
        );
    }

    return data.data() + row * cols;
}


double* Matrix::raw_data()
{
    return data.data();
}


const double* Matrix::raw_data() const
{
    return data.data();
}