#include "logistic_regression.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <random>
#include <numeric>
#include <limits>

double stable_sigmoid(double z)
{
    if (z >= 0.0)
    {
        return 1.0 / (1.0 + std::exp(-z));
    }

    double exp_z = std::exp(z);

    return exp_z / (1.0 + exp_z);
}


double dot_product(
    const std::vector<double>& x,
    const std::vector<double>& weights
)
{
    if (x.size() != weights.size())
    {
        throw std::invalid_argument("Vector size mismatch");
    }

    double result = 0.0;

    for (std::size_t j = 0; j < x.size(); ++j)
    {
        result += x[j] * weights[j];
    }

    return result;
}


double linear_output(
    const std::vector<double>& x,
    const std::vector<double>& weights,
    double bias
)
{
    return dot_product(x, weights) + bias;
}


double stable_loss(double y, double z)
{
    return std::max(z, 0.0)
           - y * z
           + std::log1p(std::exp(-std::abs(z)));
}


Gradients calculate_gradients(
    const std::vector<double>& x,
    double y,
    const std::vector<double>& weights,
    double bias
)
{
    double z = linear_output(x, weights, bias);

    double error = stable_sigmoid(z) - y;

    Gradients result;

    result.dw.resize(weights.size());
    result.db = error;

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        result.dw[j] = error * x[j];
    }

    return result;
}


BatchResult loss_and_gradients(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<double>& weights,
    double bias,
    double l2
)
{
    if (X.empty() || X.size() != y.size())
    {
        throw std::invalid_argument("Invalid dataset");
    }

    BatchResult result;

    result.loss = 0.0;
    result.dw.assign(weights.size(), 0.0);
    result.db = 0.0;

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        double z = linear_output(X[i], weights, bias);

        double error = stable_sigmoid(z) - y[i];

        result.loss += stable_loss(y[i], z);
        result.db += error;

        for (std::size_t j = 0; j < weights.size(); ++j)
        {
            result.dw[j] += error * X[i][j];
        }
    }

    double m = static_cast<double>(X.size());

    result.loss /= m;
    result.db /= m;

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        result.dw[j] /= m;
        result.dw[j] += l2 * weights[j];

        result.loss +=
            0.5 * l2 * weights[j] * weights[j];
    }

    return result;
}


static Matrix convert_to_matrix(
    const std::vector<std::vector<double>>& X
)
{
    if (X.empty() || X[0].empty())
    {
        throw std::invalid_argument("Empty dataset");
    }

    Matrix result(X.size(), X[0].size());

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        if (X[i].size() != result.get_cols())
        {
            throw std::invalid_argument(
                "Inconsistent feature count"
            );
        }

        std::copy(
            X[i].begin(),
            X[i].end(),
            result.row_data(i)
        );
    }

    return result;
}


static void validate_dataset(
    const Matrix& X,
    const std::vector<double>& y,
    std::size_t n_features
)
{
    if (X.get_rows() == 0
        || X.get_rows() != y.size()
        || X.get_cols() != n_features)
    {
        throw std::invalid_argument("Invalid dataset");
    }

    for (double label : y)
    {
        if (label != 0.0 && label != 1.0)
        {
            throw std::invalid_argument(
                "Invalid class label"
            );
        }
    }

    const double* data = X.raw_data();

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        if (!std::isfinite(data[i]))
        {
            throw std::invalid_argument(
                "Non-finite feature"
            );
        }
    }
}


static void validate_threshold(double threshold)
{
    if (!std::isfinite(threshold)
        || threshold < 0.0
        || threshold > 1.0)
    {
        throw std::invalid_argument("Invalid threshold");
    }
}


LogisticRegression::LogisticRegression(
    double learning_rate,
    int epochs,
    double l2,
    std::size_t batch_size,
    unsigned int random_seed,
    bool shuffle,
    int patience,
    int lr_patience,
    double min_delta,
    double min_lr
)
    : learning_rate(learning_rate),
      epochs(epochs),
      l2(l2),
      batch_size(batch_size),
      random_seed(random_seed),
      shuffle(shuffle),
      patience(patience),
      lr_patience(lr_patience),
      min_delta(min_delta),
      min_lr(min_lr),
      bias(0.0),
      best_epoch(0),
      best_loss(std::numeric_limits<double>::infinity()),
      updates_completed(0),
      trained(false)
{
    if (!std::isfinite(learning_rate)
        || !std::isfinite(l2)
        || !std::isfinite(min_delta)
        || !std::isfinite(min_lr)
        || learning_rate <= 0.0
        || epochs <= 0
        || l2 < 0.0
        || batch_size == 0
        || patience <= 0
        || lr_patience <= 0
        || min_delta < 0.0
        || min_lr <= 0.0
        || min_lr > learning_rate)
    {
        throw std::invalid_argument(
            "Invalid training settings"
        );
    }
}


double LogisticRegression::row_output(
    const double* row
) const
{
    double z = 0.0;

    for (std::size_t j = 0; j < weights.size(); ++j)
    {
        z += row[j] * weights[j];
    }

    return z + bias;
}


double LogisticRegression::evaluate_loss(
    const Matrix& X,
    const std::vector<double>& y
) const
{
    if (weights.empty()
        || X.get_rows() == 0
        || X.get_cols() != weights.size()
        || X.get_rows() != y.size())
    {
        throw std::invalid_argument(
            "Invalid evaluation data"
        );
    }

    double total_loss = 0.0;

    for (std::size_t i = 0; i < X.get_rows(); ++i)
    {
        double z = row_output(X.row_data(i));

        total_loss += stable_loss(y[i], z);
    }

    total_loss /= static_cast<double>(X.get_rows());

    double penalty = 0.0;

    for (double weight : weights)
    {
        penalty += weight * weight;
    }

    return total_loss + 0.5 * l2 * penalty;
}


double LogisticRegression::evaluate_loss(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y
) const
{
    Matrix converted = convert_to_matrix(X);

    return evaluate_loss(converted, y);
}


void LogisticRegression::fit(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<std::vector<double>>& X_val,
    const std::vector<double>& y_val
)
{
    Matrix train = convert_to_matrix(X);

    if (X_val.empty() && y_val.empty())
    {
        fit(train, y);
    }
    else
    {
        Matrix validation = convert_to_matrix(X_val);

        fit(train, y, &validation, &y_val);
    }
}


void LogisticRegression::fit(
    const Matrix& X,
    const std::vector<double>& y,
    const Matrix* X_val,
    const std::vector<double>* y_val,
    SharedOrders* orders
)
{
    std::size_t n_samples = X.get_rows();
    std::size_t n_features = X.get_cols();

    validate_dataset(X, y, n_features);

    if ((X_val == nullptr) != (y_val == nullptr))
    {
        throw std::invalid_argument(
            "Incomplete validation dataset"
        );
    }

    bool has_validation = X_val != nullptr;

    if (has_validation)
    {
        validate_dataset(*X_val, *y_val, n_features);
    }

    if (orders != nullptr)
    {
        if (orders->get_samples() != n_samples
            || orders->get_epochs() <
               static_cast<std::size_t>(epochs))
        {
            throw std::invalid_argument(
                "Invalid shared order dimensions"
            );
        }

        orders->reset();
    }

    trained = false;

    weights.assign(n_features, 0.0);
    bias = 0.0;

    loss_history.clear();
    val_history.clear();
    lr_history.clear();

    updates_completed = 0;
    best_epoch = 0;

    best_loss =
        std::numeric_limits<double>::infinity();

    std::vector<double> best_weights = weights;

    double best_bias = bias;

    double progress_loss =
        std::numeric_limits<double>::infinity();

    double rate = learning_rate;

    int wait = 0;
    int lr_wait = 0;

    std::vector<std::size_t> indices;

    std::vector<std::uint32_t> shared_indices;

    if (orders == nullptr)
    {
        indices.resize(n_samples);

        std::iota(
            indices.begin(),
            indices.end(),
            std::size_t{0}
        );
    }

    std::mt19937 rng(random_seed);

    std::vector<double> dw(n_features, 0.0);

    for (int epoch = 0; epoch < epochs; ++epoch)
    {
        if (orders != nullptr)
        {
            orders->read_next(shared_indices);
        }
        else if (shuffle)
        {
            std::shuffle(
                indices.begin(),
                indices.end(),
                rng
            );
        }

        for (std::size_t start = 0;
             start < n_samples;
             start += batch_size)
        {
            std::size_t count = std::min(
                batch_size,
                n_samples - start
            );

            std::fill(dw.begin(), dw.end(), 0.0);

            double db = 0.0;

            for (std::size_t i = 0; i < count; ++i)
            {
                std::size_t idx;

                if (orders != nullptr)
                {
                    idx = shared_indices[start + i];
                }
                else
                {
                    idx = indices[start + i];
                }

                const double* row = X.row_data(idx);

                double z = row_output(row);

                double error =
                    stable_sigmoid(z) - y[idx];

                db += error;

                for (std::size_t j = 0;
                     j < n_features; ++j)
                {
                    dw[j] += error * row[j];
                }
            }

            double m = static_cast<double>(count);

            for (std::size_t j = 0;
                 j < n_features; ++j)
            {
                dw[j] = dw[j] / m + l2 * weights[j];

                weights[j] -= rate * dw[j];

                if (!std::isfinite(weights[j]))
                {
                    throw std::runtime_error(
                        "Non-finite weight"
                    );
                }
            }

            bias -= rate * (db / m);

            if (!std::isfinite(bias))
            {
                throw std::runtime_error(
                    "Non-finite bias"
                );
            }

            ++updates_completed;
        }

        double train_loss = evaluate_loss(X, y);

        loss_history.push_back(train_loss);
        lr_history.push_back(rate);

        double current_loss = train_loss;

        if (has_validation)
        {
            current_loss = evaluate_loss(
                *X_val, *y_val
            );

            val_history.push_back(current_loss);
        }

        if (!std::isfinite(train_loss)
            || !std::isfinite(current_loss))
        {
            throw std::runtime_error(
                "Non-finite loss"
            );
        }

        if (current_loss < best_loss)
        {
            best_loss = current_loss;
            best_epoch = epoch + 1;

            best_weights = weights;
            best_bias = bias;
        }

        if (orders != nullptr)
        {
            continue;
        }

        if (current_loss < progress_loss - min_delta)
        {
            progress_loss = current_loss;

            wait = 0;
            lr_wait = 0;
        }
        else
        {
            ++wait;
            ++lr_wait;
        }

        if (lr_wait >= lr_patience)
        {
            double new_rate = std::max(
                rate * 0.5,
                min_lr
            );

            if (new_rate < rate)
            {
                rate = new_rate;
                lr_wait = 0;
            }
        }

        if (wait >= patience)
        {
            break;
        }
    }

    weights = best_weights;
    bias = best_bias;

    trained = true;
}

double LogisticRegression::predict_proba(
    const std::vector<double>& x
) const
{
    if (!trained)
    {
        throw std::runtime_error("Model is not trained");
    }

    if (x.size() != weights.size())
    {
        throw std::invalid_argument("Invalid feature count");
    }

    return stable_sigmoid(row_output(x.data()));
}


std::vector<double> LogisticRegression::predict_proba(
    const Matrix& X
) const
{
    if (!trained)
    {
        throw std::runtime_error("Model is not trained");
    }

    if (X.get_cols() != weights.size())
    {
        throw std::invalid_argument("Invalid feature count");
    }

    std::vector<double> probabilities(X.get_rows());

    for (std::size_t i = 0; i < X.get_rows(); ++i)
    {
        probabilities[i] = stable_sigmoid(
            row_output(X.row_data(i))
        );
    }

    return probabilities;
}


int LogisticRegression::predict(
    const std::vector<double>& x,
    double threshold
) const
{
    validate_threshold(threshold);

    return predict_proba(x) >= threshold ? 1 : 0;
}


std::vector<int> LogisticRegression::predict(
    const Matrix& X,
    double threshold
) const
{
    validate_threshold(threshold);

    std::vector<double> probabilities =
        predict_proba(X);

    std::vector<int> predictions(probabilities.size());

    for (std::size_t i = 0; i < probabilities.size(); ++i)
    {
        predictions[i] =
            probabilities[i] >= threshold ? 1 : 0;
    }

    return predictions;
}


const std::vector<double>&
LogisticRegression::get_weights() const
{
    return weights;
}


double LogisticRegression::get_bias() const
{
    return bias;
}


const std::vector<double>&
LogisticRegression::get_loss_history() const
{
    return loss_history;
}


const std::vector<double>&
LogisticRegression::get_val_history() const
{
    return val_history;
}


const std::vector<double>&
LogisticRegression::get_lr_history() const
{
    return lr_history;
}


std::size_t
LogisticRegression::get_updates_completed() const
{
    return updates_completed;
}


int LogisticRegression::get_epochs_completed() const
{
    return static_cast<int>(loss_history.size());
}


int LogisticRegression::get_best_epoch() const
{
    return best_epoch;
}


double LogisticRegression::get_best_loss() const
{
    return best_loss;
}