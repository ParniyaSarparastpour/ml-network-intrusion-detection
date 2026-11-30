#include <iostream>
#include <vector>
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

    LogisticRegression model_a(
        0.1, 100, 0.001, 2, 42, true
    );

    LogisticRegression model_b(
        0.1, 100, 0.001, 2, 42, true
    );

    model_a.fit(X, y);
    model_b.fit(X, y);

    bool same_weights =
        model_a.get_weights() == model_b.get_weights();

    bool same_bias =
        model_a.get_bias() == model_b.get_bias();

    bool same_history =
        model_a.get_loss_history() ==
        model_b.get_loss_history();

    bool same_predictions = true;

    for (const auto& sample : X)
    {
        if (model_a.predict(sample) !=
            model_b.predict(sample))
        {
            same_predictions = false;
        }
    }

    std::cout << std::boolalpha;

    std::cout << "Identical weights: "
              << same_weights << '\n';

    std::cout << "Identical bias: "
              << same_bias << '\n';

    std::cout << "Identical loss history: "
              << same_history << '\n';

    std::cout << "Identical predictions: "
              << same_predictions << '\n';

    if (same_weights && same_bias &&
        same_history && same_predictions)
    {
        std::cout << "Reproducibility test PASSED\n";
        return 0;
    }

    std::cout << "Reproducibility test FAILED\n";

    return 1;
}