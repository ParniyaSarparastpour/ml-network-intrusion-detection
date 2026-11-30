#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include "logistic_regression.hpp"

int main()
{
    std::vector<std::vector<double>> X = {
        {0.5, 1.2, -0.8},
        {0.3, -0.2, 0.7},
        {1.1, 0.4, -0.5},
        {-0.6, 0.9, 0.2}
    };

    std::vector<double> y = {
        1.0, 0.0, 1.0, 0.0
    };

    std::vector<double> weights = {
        0.4, -0.3, 0.7
    };

    double bias = 0.1;
    double l2 = 0.01;
    double epsilon = 1e-5;
    double tolerance = 1e-7;

    BatchResult analytical = loss_and_gradients(
        X, y, weights, bias, l2
    );

    std::vector<double> numerical_dw(
        weights.size(), 0.0
    );

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        std::vector<double> plus = weights;
        std::vector<double> minus = weights;

        plus[j] += epsilon;
        minus[j] -= epsilon;

        double loss_plus = loss_and_gradients(
            X, y, plus, bias, l2
        ).loss;

        double loss_minus = loss_and_gradients(
            X, y, minus, bias, l2
        ).loss;

        numerical_dw[j] =
            (loss_plus - loss_minus) / (2.0 * epsilon);
    }

    double loss_plus = loss_and_gradients(
        X, y, weights, bias + epsilon, l2
    ).loss;

    double loss_minus = loss_and_gradients(
        X, y, weights, bias - epsilon, l2
    ).loss;

    double numerical_db =
        (loss_plus - loss_minus) / (2.0 * epsilon);

    double max_error = 0.0;

    std::cout << std::fixed
              << std::setprecision(12);

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        double difference = std::abs(
            analytical.dw[j] - numerical_dw[j]
        );

        if (!std::isfinite(difference))
        {
            std::cerr << "Non-finite gradient error\n";
            return 1;
        }

        max_error = std::max(max_error, difference);

        std::cout << "\nWeight " << j + 1 << '\n';

        std::cout << "Analytical: "
                  << analytical.dw[j] << '\n';

        std::cout << "Numerical:  "
                  << numerical_dw[j] << '\n';

        std::cout << "Difference: "
                  << difference << '\n';
    }

    double bias_error = std::abs(
        analytical.db - numerical_db
    );

    if (!std::isfinite(bias_error))
    {
        std::cerr << "Non-finite bias error\n";
        return 1;
    }

    max_error = std::max(max_error, bias_error);

    std::cout << "\nBias gradient\n";

    std::cout << "Analytical: "
              << analytical.db << '\n';

    std::cout << "Numerical:  "
              << numerical_db << '\n';

    std::cout << "Difference: "
              << bias_error << '\n';

    std::cout << std::scientific;

    std::cout << "\nMaximum error: "
              << max_error << '\n';

    std::cout << "Tolerance: "
              << tolerance << '\n';

    if (max_error < tolerance)
    {
        std::cout << "Gradient check PASSED\n";
        return 0;
    }

    std::cout << "Gradient check FAILED\n";

    return 1;
}