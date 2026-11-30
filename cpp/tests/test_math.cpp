#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>

#include "logistic_regression.hpp"

bool is_close(
    double actual,
    double expected,
    double tolerance = 1e-10
)
{
    return std::isfinite(actual)
        && std::abs(actual - expected) <= tolerance;
}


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
        0.0, 0.0, 0.0
    };

    double bias = 0.0;

    BatchResult result = loss_and_gradients(
        X, y, weights, bias
    );

    std::vector<double> expected_gradients = {
        -0.2375,
        -0.1125,
        0.275
    };

    bool loss_ok = is_close(
        result.loss,
        std::log(2.0)
    );

    bool gradients_ok =
        result.dw.size() == expected_gradients.size();

    if (gradients_ok)
    {
        for (std::size_t i = 0;
             i < expected_gradients.size(); ++i)
        {
            if (!is_close(
                result.dw[i],
                expected_gradients[i]))
            {
                gradients_ok = false;
            }
        }
    }

    bool bias_ok = is_close(result.db, 0.0);

    bool sigmoid_zero_ok = is_close(
        stable_sigmoid(0.0), 0.5
    );

    bool sigmoid_extreme_ok =
        is_close(stable_sigmoid(1000.0), 1.0)
        && is_close(stable_sigmoid(-1000.0), 0.0);

    bool loss_extreme_ok =
        is_close(stable_loss(1.0, -1000.0), 1000.0)
        && is_close(stable_loss(0.0, 1000.0), 1000.0);

    std::cout << std::fixed
              << std::setprecision(10);

    std::cout << "Initial loss: "
              << result.loss << '\n';

    std::cout << "\nWeight gradients:\n";

    for (double gradient : result.dw)
    {
        std::cout << gradient << '\n';
    }

    std::cout << "\nBias gradient: "
              << result.db << '\n';

    std::cout << std::boolalpha;

    std::cout << "\nCorrect loss: "
              << loss_ok << '\n';

    std::cout << "Correct weight gradients: "
              << gradients_ok << '\n';

    std::cout << "Correct bias gradient: "
              << bias_ok << '\n';

    std::cout << "Sigmoid at zero: "
              << sigmoid_zero_ok << '\n';

    std::cout << "Extreme sigmoid values: "
              << sigmoid_extreme_ok << '\n';

    std::cout << "Extreme loss values: "
              << loss_extreme_ok << '\n';

    if (loss_ok
        && gradients_ok
        && bias_ok
        && sigmoid_zero_ok
        && sigmoid_extreme_ok
        && loss_extreme_ok)
    {
        std::cout << "\nMath test PASSED\n";

        return 0;
    }

    std::cout << "\nMath test FAILED\n";

    return 1;
}