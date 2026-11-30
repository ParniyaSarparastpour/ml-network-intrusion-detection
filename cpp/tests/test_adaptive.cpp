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

    LogisticRegression model(
        0.1,
        50,
        0.001,
        4,
        42,
        false,
        6,
        2,
        1.0,
        0.001
    );

    model.fit(X, y, X, y);

    const auto& rates = model.get_lr_history();

    std::cout << std::fixed
              << std::setprecision(10);

    std::cout << "Completed epochs: "
              << model.get_epochs_completed()
              << '\n';

    std::cout << "Best epoch: "
              << model.get_best_epoch()
              << '\n';

    std::cout << "Best loss: "
              << model.get_best_loss()
              << '\n';

    std::cout << "\nLearning rate history:\n";

    for (double rate : rates)
    {
        std::cout << rate << '\n';
    }

    double restored_loss = model.evaluate_loss(X, y);

    bool early_stopped =
        model.get_epochs_completed() < 50;

    bool rate_reduced =
        *std::min_element(rates.begin(), rates.end())
        < 0.1;

    bool restored =
        std::abs(restored_loss - model.get_best_loss())
        < 1e-12;

    std::cout << std::boolalpha;

    std::cout << "\nEarly stopping works: "
              << early_stopped << '\n';

    std::cout << "Learning rate reduction works: "
              << rate_reduced << '\n';

    std::cout << "Best parameters restored: "
              << restored << '\n';

    if (early_stopped && rate_reduced && restored)
    {
        std::cout << "Adaptive training test PASSED\n";
        return 0;
    }

    std::cout << "Adaptive training test FAILED\n";

    return 1;
}