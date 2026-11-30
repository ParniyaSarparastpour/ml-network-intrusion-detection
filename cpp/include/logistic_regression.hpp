#ifndef LOGISTIC_REGRESSION_HPP
#define LOGISTIC_REGRESSION_HPP

#include <vector>
#include <cstddef>
#include "matrix.hpp"
#include "shared_orders.hpp"

double stable_sigmoid(double z);

double dot_product(
    const std::vector<double>& x,
    const std::vector<double>& weights
);

double linear_output(
    const std::vector<double>& x,
    const std::vector<double>& weights,
    double bias
);

double stable_loss(double y, double z);

struct Gradients
{
    std::vector<double> dw;
    double db;
};

Gradients calculate_gradients(
    const std::vector<double>& x,
    double y,
    const std::vector<double>& weights,
    double bias
);

struct BatchResult
{
    double loss;
    std::vector<double> dw;
    double db;
};

BatchResult loss_and_gradients(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    const std::vector<double>& weights,
    double bias,
    double l2 = 0.0
);

class LogisticRegression
{
private:
    double learning_rate;
    int epochs;
    double l2;

    std::size_t batch_size;
    unsigned int random_seed;
    bool shuffle;

    int patience;
    int lr_patience;

    double min_delta;
    double min_lr;

    std::vector<double> weights;
    double bias;

    std::vector<double> loss_history;
    std::vector<double> val_history;
    std::vector<double> lr_history;

    int best_epoch;
    double best_loss;

    std::size_t updates_completed;

    bool trained;

    double row_output(const double* row) const;

public:
    LogisticRegression(
        double learning_rate = 0.1,
        int epochs = 100,
        double l2 = 0.0,
        std::size_t batch_size = 4096,
        unsigned int random_seed = 42,
        bool shuffle = true,
        int patience = 20,
        int lr_patience = 8,
        double min_delta = 1e-5,
        double min_lr = 0.001
    );

    void fit(
        const std::vector<std::vector<double>>& X,
        const std::vector<double>& y,
        const std::vector<std::vector<double>>& X_val = {},
        const std::vector<double>& y_val = {}
    );

 void fit(
    const Matrix& X,
    const std::vector<double>& y,
    const Matrix* X_val = nullptr,
    const std::vector<double>* y_val = nullptr,
    SharedOrders* orders = nullptr
);

    double evaluate_loss(
        const Matrix& X,
        const std::vector<double>& y
    ) const;

    double evaluate_loss(
        const std::vector<std::vector<double>>& X,
        const std::vector<double>& y
    ) const;

    double predict_proba(
        const std::vector<double>& x
    ) const;

    std::vector<double> predict_proba(
        const Matrix& X
    ) const;

    int predict(
        const std::vector<double>& x,
        double threshold = 0.5
    ) const;

    std::vector<int> predict(
        const Matrix& X,
        double threshold = 0.5
    ) const;

    const std::vector<double>& get_weights() const;

    double get_bias() const;

    const std::vector<double>& get_loss_history() const;

    const std::vector<double>& get_val_history() const;

    const std::vector<double>& get_lr_history() const;

    std::size_t get_updates_completed() const;

    int get_epochs_completed() const;

    int get_best_epoch() const;

    double get_best_loss() const;
};

#endif