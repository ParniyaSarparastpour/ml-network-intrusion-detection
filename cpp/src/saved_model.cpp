#include "saved_model.hpp"
#include "logistic_regression.hpp"

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <cmath>
#include <locale>

SavedModel::SavedModel(
    const std::vector<double>& weights,
    double bias,
    double threshold
)
    : weights(weights),
      bias(bias),
      threshold(threshold)
{
    if (weights.empty()
        || !std::isfinite(bias)
        || !std::isfinite(threshold)
        || threshold < 0.0
        || threshold > 1.0)
    {
        throw std::invalid_argument(
            "Invalid model parameters"
        );
    }

    for (double weight : weights)
    {
        if (!std::isfinite(weight))
        {
            throw std::invalid_argument(
                "Invalid model weight"
            );
        }
    }
}


void SavedModel::save(
    const std::string& path
) const
{
    std::ofstream file(path);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot create model file"
        );
    }

    file.imbue(std::locale::classic());

    file << std::setprecision(17);

    file << "ML_IDS_LR_V1\n";

    file << weights.size() << '\n';
    file << bias << '\n';
    file << threshold << '\n';

    for (double weight : weights)
    {
        file << weight << '\n';
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Model writing failed"
        );
    }
}


SavedModel SavedModel::load(
    const std::string& path
)
{
    std::ifstream file(path);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot open model file"
        );
    }

    file.imbue(std::locale::classic());

    std::string version;

    if (!(file >> version)
        || version != "ML_IDS_LR_V1")
    {
        throw std::runtime_error(
            "Unsupported model format"
        );
    }

    std::size_t count;
    double bias;
    double threshold;

    if (!(file >> count >> bias >> threshold)
        || count == 0
        || count > 1000000)
    {
        throw std::runtime_error(
            "Invalid model header"
        );
    }

    std::vector<double> weights(count);

    for (double& weight : weights)
    {
        if (!(file >> weight))
        {
            throw std::runtime_error(
                "Cannot read model weight"
            );
        }
    }

    std::string extra;

    if (file >> extra)
    {
        throw std::runtime_error(
            "Unexpected model data"
        );
    }

    return SavedModel(
        weights, bias, threshold
    );
}


std::vector<double> SavedModel::predict_proba(
    const Matrix& X
) const
{
    if (X.get_cols() != weights.size())
    {
        throw std::invalid_argument(
            "Invalid feature count"
        );
    }

    std::vector<double> probabilities(
        X.get_rows()
    );

    for (std::size_t i = 0;
         i < X.get_rows(); ++i)
    {
        const double* row = X.row_data(i);

        double z = 0.0;

        for (std::size_t j = 0;
             j < weights.size(); ++j)
        {
            if (!std::isfinite(row[j]))
            {
                throw std::invalid_argument(
                    "Non-finite feature"
                );
            }

            z += row[j] * weights[j];
        }

        z += bias;

        if (!std::isfinite(z))
        {
            throw std::runtime_error(
                "Non-finite linear output"
            );
        }

        probabilities[i] = stable_sigmoid(z);
    }

    return probabilities;
}


std::vector<int> SavedModel::predict(
    const Matrix& X
) const
{
    auto probabilities = predict_proba(X);

    std::vector<int> predictions(
        probabilities.size()
    );

    for (std::size_t i = 0;
         i < probabilities.size(); ++i)
    {
        predictions[i] =
            probabilities[i] >= threshold ? 1 : 0;
    }

    return predictions;
}


const std::vector<double>&
SavedModel::get_weights() const
{
    return weights;
}


double SavedModel::get_bias() const
{
    return bias;
}


double SavedModel::get_threshold() const
{
    return threshold;
}