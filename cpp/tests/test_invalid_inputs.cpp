#include <iostream>
#include <vector>
#include <stdexcept>
#include <limits>
#include "logistic_regression.hpp"

int main()
{
    int passed = 0;

    std::vector<std::vector<double>> X = {
        {0.5, 1.2, -0.8},
        {0.3, -0.2, 0.7}
    };

    std::vector<double> y = {1.0, 0.0};

    try
    {
        LogisticRegression model;
        model.fit({}, {});
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Empty dataset: PASSED\n";
    }

    try
    {
        LogisticRegression model;
        model.fit(X, {1.0});
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Invalid label count: PASSED\n";
    }

    try
    {
        LogisticRegression model;
        model.fit(X, {1.0, 2.0});
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Invalid class label: PASSED\n";
    }

    try
    {
        LogisticRegression model(-0.1);
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Invalid learning rate: PASSED\n";
    }

    try
    {
        LogisticRegression model;
        model.predict(X[0]);
    }
    catch (const std::runtime_error&)
    {
        ++passed;
        std::cout << "Untrained prediction: PASSED\n";
    }

    try
    {
        LogisticRegression model;

        auto invalid_X = X;

        invalid_X[0][0] =
            std::numeric_limits<double>::infinity();

        model.fit(invalid_X, y);
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Non-finite feature: PASSED\n";
    }

    try
    {
        LogisticRegression model;

        auto invalid_X = X;

        invalid_X[0].pop_back();

        model.fit(invalid_X, y);
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Invalid feature count: PASSED\n";
    }

    try
    {
        LogisticRegression model;

        model.fit(X, y);
        model.predict(X[0], 1.5);
    }
    catch (const std::invalid_argument&)
    {
        ++passed;
        std::cout << "Invalid threshold: PASSED\n";
    }

    std::cout << "\nPassed tests: "
              << passed << "/8\n";

    if (passed == 8)
    {
        std::cout << "Input validation test PASSED\n";
        return 0;
    }

    std::cout << "Input validation test FAILED\n";

    return 1;
}