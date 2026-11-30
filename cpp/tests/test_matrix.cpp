#include <iostream>
#include <stdexcept>
#include "matrix.hpp"

int main()
{
    Matrix X(3, 3);

    double value = 1.0;

    for (std::size_t i = 0; i < X.get_rows(); ++i)
    {
        for (std::size_t j = 0; j < X.get_cols(); ++j)
        {
            X(i, j) = value;
            value += 1.0;
        }
    }

    std::cout << "Rows: "
              << X.get_rows() << '\n';

    std::cout << "Columns: "
              << X.get_cols() << '\n';

    std::cout << "Total elements: "
              << X.size() << '\n';

    std::cout << "\nMatrix:\n";

    for (std::size_t i = 0; i < X.get_rows(); ++i)
    {
        for (std::size_t j = 0; j < X.get_cols(); ++j)
        {
            std::cout << X(i, j) << ' ';
        }

        std::cout << '\n';
    }

    const double* data = X.raw_data();

    std::cout << "\nContiguous memory:\n";

    bool correct_values = true;

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        std::cout << data[i] << ' ';

        if (data[i] != static_cast<double>(i + 1))
        {
            correct_values = false;
        }
    }

    std::cout << "\n\nSecond row:\n";

    const double* row = X.row_data(1);

    for (std::size_t j = 0; j < X.get_cols(); ++j)
    {
        std::cout << row[j] << ' ';
    }

    std::cout << '\n';

    bool correct_row =
        row[0] == 4.0 &&
        row[1] == 5.0 &&
        row[2] == 6.0;

    bool contiguous =
        X.row_data(1) == X.row_data(0) + 3 &&
        X.row_data(2) == X.row_data(1) + 3;

    bool bounds_checked = false;

    try
    {
        X(3, 0) = 10.0;
    }
    catch (const std::out_of_range&)
    {
        bounds_checked = true;
    }

    std::cout << std::boolalpha;

    std::cout << "\nCorrect values: "
              << correct_values << '\n';

    std::cout << "Correct row access: "
              << correct_row << '\n';

    std::cout << "Contiguous memory: "
              << contiguous << '\n';

    std::cout << "Bounds checking: "
              << bounds_checked << '\n';

    if (correct_values &&
        correct_row &&
        contiguous &&
        bounds_checked)
    {
        std::cout << "Matrix test PASSED\n";

        return 0;
    }

    std::cout << "Matrix test FAILED\n";

    return 1;
}