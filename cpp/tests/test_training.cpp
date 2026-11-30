#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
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
        1000,
        0.001
    );

    model.fit(X, y);

    std::cout << std::fixed
              << std::setprecision(10);

    const auto& history = model.get_loss_history();

    std::cout << "Epochs: "
              << history.size() << '\n';

    std::cout << "Initial loss: "
              << history.front() << '\n';

    std::cout << "Last recorded loss: "
              << history.back() << '\n';

    std::cout << "\nFinal weights:\n";

    for (double weight : model.get_weights())
    {
        std::cout << weight << '\n';
    }

    std::cout << "\nFinal bias: "
              << model.get_bias() << '\n';

    int correct = 0;

    std::cout << "\nPredictions:\n";

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        double probability = model.predict_proba(X[i]);

        int prediction = model.predict(X[i]);

        std::cout << "Sample " << i + 1
                  << " | Probability: " << probability
                  << " | Predicted: " << prediction
                  << " | Actual: " << y[i] << '\n';

        if (prediction == y[i])
        {
            ++correct;
        }
    }

    double accuracy =
        static_cast<double>(correct) /
        static_cast<double>(X.size());

    std::cout << "\nAccuracy: "
              << accuracy << '\n';

    double final_loss = loss_and_gradients(
        X,
        y,
        model.get_weights(),
        model.get_bias(),
        0.001
    ).loss;

    std::cout << "Final objective: "
              << final_loss << '\n';

    if (accuracy == 1.0
        && final_loss < history.front()
        && std::isfinite(final_loss))
    {
        std::cout << "Training test PASSED\n";
        return 0;
    }

    std::cout << "Training test FAILED\n";

    return 1;
}