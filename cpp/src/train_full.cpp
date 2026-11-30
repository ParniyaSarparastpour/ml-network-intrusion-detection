#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <vector>
#include <string>
#include <cmath>
#include <stdexcept>

#include "dataset.hpp"
#include "logistic_regression.hpp"

int main()
{
    try
    {
        std::string directory =
            "../data/processed/cpp/";

        std::cout << "Loading training data...\n";

        Dataset train = load_dataset(
            directory + "X_train.bin",
            directory + "y_train.bin"
        );

        std::cout << "Loading validation data...\n";

        Dataset val = load_dataset(
            directory + "X_val.bin",
            directory + "y_val.bin"
        );

        if (train.X.get_rows() != 1207247
            || val.X.get_rows() != 258696
            || train.X.get_cols() != 69
            || val.X.get_cols() != 69)
        {
            throw std::runtime_error(
                "Unexpected dataset dimensions"
            );
        }

        std::cout << "Training samples: "
                  << train.X.get_rows() << '\n';

        std::cout << "Validation samples: "
                  << val.X.get_rows() << '\n';

        std::cout << "Features: "
                  << train.X.get_cols() << '\n';

        LogisticRegression model(
            0.5,
            100,
            0.000001,
            4096,
            42,
            true,
            20,
            8,
            0.00001,
            0.001
        );

        std::cout << "\nTraining started..."
                  << std::endl;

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

        std::cout << "Training finished\n";

        auto pred_start =
            std::chrono::steady_clock::now();

        auto probabilities =
            model.predict_proba(val.X);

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

        std::ofstream prediction_file(
            directory + "full_predictions.csv"
        );

        if (!prediction_file)
        {
            throw std::runtime_error(
                "Cannot create prediction file"
            );
        }

        prediction_file
            << "row,actual,probability,predicted\n";

        prediction_file << std::setprecision(17);

        for (std::size_t i = 0;
             i < probabilities.size(); ++i)
        {
            double probability = probabilities[i];

            if (!std::isfinite(probability)
                || probability < 0.0
                || probability > 1.0)
            {
                throw std::runtime_error(
                    "Invalid prediction"
                );
            }

            int actual =
                static_cast<int>(val.y[i]);

            int predicted =
                probability >= 0.5 ? 1 : 0;

            if (actual == 0 && predicted == 0)
                ++tn;
            else if (actual == 0 && predicted == 1)
                ++fp;
            else if (actual == 1 && predicted == 0)
                ++fn;
            else
                ++tp;

            prediction_file
                << i << ','
                << actual << ','
                << probability << ','
                << predicted << '\n';
        }

        prediction_file.close();

        if (!prediction_file)
        {
            throw std::runtime_error(
                "Prediction writing failed"
            );
        }

        double accuracy =
            static_cast<double>(tp + tn)
            / static_cast<double>(val.y.size());

        double precision =
            tp + fp == 0 ? 0.0 :
            static_cast<double>(tp)
            / static_cast<double>(tp + fp);

        double recall =
            tp + fn == 0 ? 0.0 :
            static_cast<double>(tp)
            / static_cast<double>(tp + fn);

        double f1 =
            precision + recall == 0.0 ? 0.0 :
            2.0 * precision * recall
            / (precision + recall);

        double fpr =
            fp + tn == 0 ? 0.0 :
            static_cast<double>(fp)
            / static_cast<double>(fp + tn);

        double train_loss =
            model.evaluate_loss(train.X, train.y);

        double val_loss =
            model.evaluate_loss(val.X, val.y);

        std::ofstream history_file(
            directory + "full_history.csv"
        );

        if (!history_file)
        {
            throw std::runtime_error(
                "Cannot create history file"
            );
        }

        history_file
            << "epoch,train_loss,val_loss,learning_rate\n";

        history_file << std::setprecision(17);

        const auto& train_history =
            model.get_loss_history();

        const auto& val_history =
            model.get_val_history();

        const auto& lr_history =
            model.get_lr_history();

        for (std::size_t i = 0;
             i < train_history.size(); ++i)
        {
            history_file
                << i + 1 << ','
                << train_history[i] << ','
                << val_history[i] << ','
                << lr_history[i] << '\n';
        }

        history_file.close();

        if (!history_file)
        {
            throw std::runtime_error(
                "History writing failed"
            );
        }

        std::ofstream weights_file(
            directory + "full_weights.csv"
        );

        if (!weights_file)
        {
            throw std::runtime_error(
                "Cannot create weights file"
            );
        }

        weights_file << "index,weight\n";
        weights_file << std::setprecision(17);

        double weight_norm = 0.0;

        const auto& weights = model.get_weights();

        for (std::size_t j = 0;
             j < weights.size(); ++j)
        {
            weights_file
                << j << ','
                << weights[j] << '\n';

            weight_norm += weights[j] * weights[j];
        }

        weights_file
            << "bias," << model.get_bias() << '\n';

        weights_file.close();

        if (!weights_file)
        {
            throw std::runtime_error(
                "Weights writing failed"
            );
        }

        weight_norm = std::sqrt(weight_norm);

        std::cout << std::fixed
                  << std::setprecision(8);

        std::cout << "\nCompleted epochs: "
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

        std::cout << "\nWeight norm: "
                  << weight_norm << '\n';

        std::cout << "Bias: "
                  << model.get_bias() << '\n';

        std::cout << "\nPrediction file saved\n";
        std::cout << "History file saved\n";
        std::cout << "Weights file saved\n";

        std::cout
            << "\nFull training completed successfully\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}