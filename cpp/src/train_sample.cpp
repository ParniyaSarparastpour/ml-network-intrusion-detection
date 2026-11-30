#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <cmath>
#include <exception>

#include "dataset.hpp"
#include "logistic_regression.hpp"

double safe_divide(double a, double b)
{
    return b == 0.0 ? 0.0 : a / b;
}


int main()
{
    try
    {
        std::string directory =
            "../data/processed/cpp/";

        std::cout << "Loading training data...\n";

        Dataset train = load_dataset(
            directory + "X_train_sample.bin",
            directory + "y_train_sample.bin"
        );

        std::cout << "Loading validation data...\n";

        Dataset val = load_dataset(
            directory + "X_val_sample.bin",
            directory + "y_val_sample.bin"
        );

        std::cout << "Training samples: "
                  << train.X.get_rows() << '\n';

        std::cout << "Validation samples: "
                  << val.X.get_rows() << '\n';

        std::cout << "Features: "
                  << train.X.get_cols() << '\n';

        LogisticRegression model(
            0.5,
            1000,
            0.000001,
            4096,
            42,
            true,
            40,
            15,
            0.00001,
            0.001
        );

        std::cout << "\nTraining started...\n";

        auto train_start =
            std::chrono::steady_clock::now();

        model.fit(
            train.X,
            train.y,
            &val.X,
            &val.y
        );

        auto train_end =
            std::chrono::steady_clock::now();

        double training_time =
            std::chrono::duration<double>(
                train_end - train_start
            ).count();

        auto pred_start =
            std::chrono::steady_clock::now();

        auto probabilities =
            model.predict_proba(val.X);

        std::vector<int> predictions(
            probabilities.size()
        );

        for (std::size_t i = 0;
             i < probabilities.size(); ++i)
        {
            predictions[i] =
                probabilities[i] >= 0.5 ? 1 : 0;
        }

        auto pred_end =
            std::chrono::steady_clock::now();

        double prediction_time =
            std::chrono::duration<double>(
                pred_end - pred_start
            ).count();

        std::size_t tn = 0;
        std::size_t fp = 0;
        std::size_t fn = 0;
        std::size_t tp = 0;

        for (std::size_t i = 0;
             i < predictions.size(); ++i)
        {
            int actual = static_cast<int>(
                val.y[i]
            );

            int predicted = predictions[i];

            if (!std::isfinite(probabilities[i]))
            {
                throw std::runtime_error(
                    "Non-finite prediction"
                );
            }

            if (actual == 0 && predicted == 0)
                ++tn;

            else if (actual == 0 && predicted == 1)
                ++fp;

            else if (actual == 1 && predicted == 0)
                ++fn;

            else
                ++tp;
        }

        double accuracy = safe_divide(
            static_cast<double>(tp + tn),
            static_cast<double>(tp + tn + fp + fn)
        );

        double precision = safe_divide(
            static_cast<double>(tp),
            static_cast<double>(tp + fp)
        );

        double recall = safe_divide(
            static_cast<double>(tp),
            static_cast<double>(tp + fn)
        );

        double f1 = safe_divide(
            2.0 * precision * recall,
            precision + recall
        );

        double fpr = safe_divide(
            static_cast<double>(fp),
            static_cast<double>(fp + tn)
        );

        double train_loss = model.evaluate_loss(
            train.X,
            train.y
        );

        double val_loss = model.evaluate_loss(
            val.X,
            val.y
        );

        std::cout << std::fixed
                  << std::setprecision(8);

        std::cout << "\nTraining completed\n";

        std::cout << "Completed epochs: "
                  << model.get_epochs_completed()
                  << '\n';

        std::cout << "Best epoch: "
                  << model.get_best_epoch()
                  << '\n';

        std::cout << "Parameter updates: "
                  << model.get_updates_completed()
                  << '\n';

        std::cout << "Best validation loss: "
                  << model.get_best_loss()
                  << '\n';

        std::cout << "Training loss: "
                  << train_loss << '\n';

        std::cout << "Validation loss: "
                  << val_loss << '\n';

        std::cout << "Training time: "
                  << training_time
                  << " seconds\n";

        std::cout << "Prediction time: "
                  << prediction_time
                  << " seconds\n";

        std::cout << "\nValidation metrics:\n";

        std::cout << "Accuracy: "
                  << accuracy << '\n';

        std::cout << "Precision: "
                  << precision << '\n';

        std::cout << "Recall: "
                  << recall << '\n';

        std::cout << "F1-score: "
                  << f1 << '\n';

        std::cout << "False positive rate: "
                  << fpr << '\n';

        std::cout << "\nConfusion matrix:\n";

        std::cout << "TN: " << tn << '\n';
        std::cout << "FP: " << fp << '\n';
        std::cout << "FN: " << fn << '\n';
        std::cout << "TP: " << tp << '\n';

        double weight_norm = 0.0;

        for (double weight : model.get_weights())
        {
            weight_norm += weight * weight;
        }

        weight_norm = std::sqrt(weight_norm);

        std::cout << "\nWeight norm: "
                  << weight_norm << '\n';

        std::cout << "Bias: "
                  << model.get_bias() << '\n';

        std::cout << "\nSample training completed successfully\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}