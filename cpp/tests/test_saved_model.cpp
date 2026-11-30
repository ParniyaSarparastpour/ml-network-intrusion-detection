#include <iostream>
#include <iomanip>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <string>
#include <locale>

#include "saved_model.hpp"
#include "dataset.hpp"

int main()
{
    try
    {
        SavedModel model = SavedModel::load(
            "../results/models/logistic_regression_cpp.txt"
        );

        std::cout << "Model loaded successfully\n";

        model.save("model_roundtrip.txt");

        SavedModel restored = SavedModel::load(
            "model_roundtrip.txt"
        );

        bool same_parameters =
            model.get_weights() == restored.get_weights()
            && model.get_bias() == restored.get_bias()
            && model.get_threshold() == restored.get_threshold();

        std::cout << std::boolalpha;

        std::cout << "Identical saved parameters: "
                  << same_parameters << '\n';

        Dataset val = load_dataset(
            "../data/processed/cpp/X_val.bin",
            "../data/processed/cpp/y_val.bin"
        );

        auto probabilities =
            restored.predict_proba(val.X);

        std::ifstream reference(
            "../data/processed/cpp/full_predictions.csv"
        );

        if (!reference)
        {
            throw std::runtime_error(
                "Cannot open reference predictions"
            );
        }

        reference.imbue(std::locale::classic());

        std::string line;

        std::getline(reference, line);

        if (line != "row,actual,probability,predicted")
        {
            throw std::runtime_error(
                "Invalid reference header"
            );
        }

        double max_error = 0.0;

        std::size_t different_predictions = 0;
        std::size_t correct = 0;

        for (std::size_t i = 0;
             i < probabilities.size(); ++i)
        {
            if (!std::getline(reference, line))
            {
                throw std::runtime_error(
                    "Missing reference prediction"
                );
            }

            std::replace(
                line.begin(), line.end(), ',', ' '
            );

            std::istringstream row(line);

            row.imbue(std::locale::classic());

            std::size_t index;
            int actual;
            double expected_probability;
            int expected_prediction;

            if (!(row >> index
                      >> actual
                      >> expected_probability
                      >> expected_prediction))
            {
                throw std::runtime_error(
                    "Invalid reference row"
                );
            }

            if (index != i || actual != val.y[i]
                || !std::isfinite(expected_probability)
                || expected_probability < 0.0
                || expected_probability > 1.0
                || (expected_prediction != 0
                    && expected_prediction != 1))
            {
                throw std::runtime_error(
                    "Reference data mismatch"
                );
            }

            double difference = std::abs(
                probabilities[i] - expected_probability
            );

            max_error = std::max(
                max_error, difference
            );

            int prediction =
                probabilities[i] >= restored.get_threshold()
                ? 1 : 0;

            if (prediction != expected_prediction)
            {
                ++different_predictions;
            }

            if (prediction == actual)
            {
                ++correct;
            }
        }

        if (std::getline(reference, line))
        {
            throw std::runtime_error(
                "Unexpected reference rows"
            );
        }

        double accuracy =
            static_cast<double>(correct)
            / static_cast<double>(val.y.size());

        std::cout << std::scientific
                  << std::setprecision(12);

        std::cout << "Maximum probability difference: "
                  << max_error << '\n';

        std::cout << "Different predictions: "
                  << different_predictions << '\n';

        std::cout << std::fixed
                  << std::setprecision(8);

        std::cout << "Validation accuracy: "
                  << accuracy << '\n';

        if (same_parameters
            && max_error < 1e-12
            && different_predictions == 0)
        {
            std::cout << "Saved model test PASSED\n";

            return 0;
        }

        std::cout << "Saved model test FAILED\n";

        return 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}