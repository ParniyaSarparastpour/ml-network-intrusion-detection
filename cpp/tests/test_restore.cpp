#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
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

    std::vector<double> y_val = {
        0.0, 1.0, 0.0, 1.0
    };

    LogisticRegression model(
        0.1, 20, 0.001,
        4, 42, false,
        5, 2, 1e-5, 0.001
    );

    model.fit(X, y, X, y_val);

    int best_epoch = model.get_best_epoch();
    int completed = model.get_epochs_completed();

    LogisticRegression reference(
        0.1, best_epoch, 0.001,
        4, 42, false
    );

    reference.fit(X, y);

    double weight_error = 0.0;

    for (std::size_t j = 0;
         j < model.get_weights().size(); ++j)
    {
        double difference = std::abs(
            model.get_weights()[j]
            - reference.get_weights()[j]
        );

        weight_error = std::max(
            weight_error, difference
        );
    }

    double bias_error = std::abs(
        model.get_bias() - reference.get_bias()
    );

    double restored_loss = model.evaluate_loss(
        X, y_val
    );

    double loss_error = std::abs(
        restored_loss - model.get_best_loss()
    );

    std::cout << "Completed epochs: "
              << completed << '\n';

    std::cout << "Best epoch: "
              << best_epoch << '\n';

    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Weight difference: "
              << weight_error << '\n';

    std::cout << "Bias difference: "
              << bias_error << '\n';

    std::cout << "Loss difference: "
              << loss_error << '\n';

    if (best_epoch < completed
        && weight_error < 1e-12
        && bias_error < 1e-12
        && loss_error < 1e-12)
    {
        std::cout << "Parameter restoration test PASSED\n";
        return 0;
    }

    std::cout << "Parameter restoration test FAILED\n";

    return 1;
}