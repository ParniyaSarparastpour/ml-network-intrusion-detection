#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include "matrix.hpp"
#include "logistic_regression.hpp"

int main()
{
    std::vector<std::vector<double>> old_X = {
        {0.5, 1.2, -0.8},
        {0.3, -0.2, 0.7},
        {1.1, 0.4, -0.5},
        {-0.6, 0.9, 0.2}
    };

    std::vector<double> y = {
        1.0, 0.0, 1.0, 0.0
    };

    Matrix X(4, 3);

    for (std::size_t i = 0; i < 4; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            X(i, j) = old_X[i][j];
        }
    }

    LogisticRegression model_a(
        0.1, 1000, 0.001,
        2, 42, true
    );

    LogisticRegression model_b(
        0.1, 1000, 0.001,
        2, 42, true
    );

    model_a.fit(old_X, y);

    model_b.fit(X, y);

    double weight_error = 0.0;

    for (std::size_t j = 0; j < 3; ++j)
    {
        double difference = std::abs(
            model_a.get_weights()[j]
            - model_b.get_weights()[j]
        );

        weight_error = std::max(
            weight_error, difference
        );
    }

    double bias_error = std::abs(
        model_a.get_bias() - model_b.get_bias()
    );

    double loss_error = std::abs(
        model_a.get_best_loss()
        - model_b.get_best_loss()
    );

    auto probabilities = model_b.predict_proba(X);

    auto predictions = model_b.predict(X);

    double probability_error = 0.0;

    int correct = 0;

    for (std::size_t i = 0; i < y.size(); ++i)
    {
        double difference = std::abs(
            model_a.predict_proba(old_X[i])
            - probabilities[i]
        );

        probability_error = std::max(
            probability_error, difference
        );

        if (predictions[i] == y[i])
        {
            ++correct;
        }
    }

    bool same_history =
        model_a.get_loss_history()
        == model_b.get_loss_history();

    double accuracy =
        static_cast<double>(correct)
        / static_cast<double>(y.size());

    std::cout << std::scientific
              << std::setprecision(12);

    std::cout << "Weight difference: "
              << weight_error << '\n';

    std::cout << "Bias difference: "
              << bias_error << '\n';

    std::cout << "Loss difference: "
              << loss_error << '\n';

    std::cout << "Probability difference: "
              << probability_error << '\n';

    std::cout << std::boolalpha;

    std::cout << "Identical loss history: "
              << same_history << '\n';

    std::cout << std::fixed
              << std::setprecision(10);

    std::cout << "Final loss: "
              << model_b.get_best_loss() << '\n';

    std::cout << "Accuracy: "
              << accuracy << '\n';

    if (weight_error < 1e-12
        && bias_error < 1e-12
        && loss_error < 1e-12
        && probability_error < 1e-12
        && same_history
        && accuracy == 1.0
        && model_b.get_updates_completed() == 2000)
    {
        std::cout << "Matrix training test PASSED\n";

        return 0;
    }

    std::cout << "Matrix training test FAILED\n";

    return 1;
}