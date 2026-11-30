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

    double learning_rate = 0.1;
    double l2 = 0.001;

    LogisticRegression model(
        learning_rate, 1, l2, 3, 42, false
    );

    model.fit(X, y);

    std::vector<double> weights(3, 0.0);
    double bias = 0.0;

    std::vector<std::vector<double>> X_first = {
        X[0], X[1], X[2]
    };

    std::vector<double> y_first = {
        y[0], y[1], y[2]
    };

    BatchResult first = loss_and_gradients(
        X_first, y_first, weights, bias, l2
    );

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        weights[j] -= learning_rate * first.dw[j];
    }

    bias -= learning_rate * first.db;

    std::vector<std::vector<double>> X_last = {
        X[3]
    };

    std::vector<double> y_last = {
        y[3]
    };

    BatchResult last = loss_and_gradients(
        X_last, y_last, weights, bias, l2
    );

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        weights[j] -= learning_rate * last.dw[j];
    }

    bias -= learning_rate * last.db;

    double max_error = 0.0;

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        double difference = std::abs(
            weights[j] - model.get_weights()[j]
        );

        max_error = std::max(max_error, difference);
    }

    double bias_error = std::abs(
        bias - model.get_bias()
    );

    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Weight difference: "
              << max_error << '\n';

    std::cout << "Bias difference: "
              << bias_error << '\n';

    std::cout << "Parameter updates: "
              << model.get_updates_completed() << '\n';

    if (max_error < 1e-12 &&
        bias_error < 1e-12 &&
        model.get_updates_completed() == 2)
    {
        std::cout << "Partial batch test PASSED\n";
        return 0;
    }

    std::cout << "Partial batch test FAILED\n";

    return 1;
}