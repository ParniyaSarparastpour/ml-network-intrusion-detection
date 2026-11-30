#define NOMINMAX

#include <windows.h>
#include <psapi.h>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <string>
#include <algorithm>

#include "dataset.hpp"
#include "logistic_regression.hpp"
#include "shared_orders.hpp"

struct MemoryInfo
{
    double current;
    double peak;
};


MemoryInfo get_memory()
{
    PROCESS_MEMORY_COUNTERS counters{};

    counters.cb = sizeof(counters);

    if (!GetProcessMemoryInfo(
        GetCurrentProcess(),
        &counters,
        sizeof(counters)))
    {
        throw std::runtime_error(
            "Cannot obtain memory information"
        );
    }

    double mib = 1024.0 * 1024.0;

    return {
        counters.WorkingSetSize / mib,
        counters.PeakWorkingSetSize / mib
    };
}


int main(int argc, char* argv[])
{
    try
    {
        std::string mode =
            argc > 1 ? argv[1] : "sample";

        if (mode != "sample" && mode != "full")
        {
            throw std::invalid_argument(
                "Invalid experiment mode"
            );
        }

        std::string directory =
            "../data/processed/cpp/";

        std::string suffix =
            mode == "sample" ? "_sample" : "";

        MemoryInfo initial = get_memory();

        auto load_start =
            std::chrono::steady_clock::now();

        Dataset train = load_dataset(
            directory + "X_train" + suffix + ".bin",
            directory + "y_train" + suffix + ".bin"
        );

        Dataset val = load_dataset(
            directory + "X_val" + suffix + ".bin",
            directory + "y_val" + suffix + ".bin"
        );

        auto load_end =
            std::chrono::steady_clock::now();

        double load_time =
            std::chrono::duration<double>(
                load_end - load_start
            ).count();

        MemoryInfo loaded = get_memory();

        SharedOrders orders(
            directory + "shared_orders_" + mode + ".bin"
        );

        LogisticRegression model(
            0.5,
            100,
            0.000001,
            4096,
            42,
            false
        );

        std::cout << "Experiment: "
                  << mode << '\n';

        std::cout << "Training samples: "
                  << train.X.get_rows() << '\n';

        std::cout << "Validation samples: "
                  << val.X.get_rows() << '\n';

        std::cout << "Training started..."
                  << std::endl;

        auto start =
            std::chrono::steady_clock::now();

        model.fit(
            train.X,
            train.y,
            &val.X,
            &val.y,
            &orders
        );

        auto end =
            std::chrono::steady_clock::now();

        double training_time =
            std::chrono::duration<double>(
                end - start
            ).count();

        MemoryInfo trained = get_memory();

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

        MemoryInfo predicted = get_memory();

        std::string prefix =
            directory + "shared_cpp_" + mode;

        std::ofstream weights_file(
            prefix + "_weights.csv"
        );

        std::ofstream history_file(
            prefix + "_history.csv"
        );

        std::ofstream prediction_file(
            prefix + "_probabilities.csv"
        );

        if (!weights_file || !history_file
            || !prediction_file)
        {
            throw std::runtime_error(
                "Cannot create result files"
            );
        }

        weights_file << std::setprecision(17);
        history_file << std::setprecision(17);
        prediction_file << std::setprecision(17);

        for (double weight : model.get_weights())
        {
            weights_file << weight << '\n';
        }

        weights_file << model.get_bias() << '\n';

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
                << train_history[i] << ','
                << val_history[i] << ','
                << lr_history[i] << '\n';
        }

        std::size_t correct = 0;

        for (std::size_t i = 0;
             i < probabilities.size(); ++i)
        {
            prediction_file
                << probabilities[i] << '\n';

            int prediction =
                probabilities[i] >= 0.5 ? 1 : 0;

            if (prediction == val.y[i])
            {
                ++correct;
            }
        }

        weights_file.close();
        history_file.close();
        prediction_file.close();

        if (!weights_file || !history_file
            || !prediction_file)
        {
            throw std::runtime_error(
                "Result writing failed"
            );
        }

        double accuracy =
            static_cast<double>(correct)
            / static_cast<double>(val.y.size());

        std::size_t expected_updates =
            ((train.X.get_rows() + 4095) / 4096)
            * 100;

        bool passed =
            model.get_epochs_completed() == 100
            && orders.get_epochs_read() == 100
            && model.get_updates_completed()
               == expected_updates
            && std::all_of(
                lr_history.begin(),
                lr_history.end(),
                [](double rate)
                {
                    return rate == 0.5;
                }
            );

        if (!passed)
        {
            throw std::runtime_error(
                "Unexpected training schedule"
            );
        }

        std::cout << std::fixed
                  << std::setprecision(10);

        std::cout << "\nCompleted epochs: "
                  << model.get_epochs_completed()
                  << '\n';

        std::cout << "Shared orders consumed: "
                  << orders.get_epochs_read()
                  << '\n';

        std::cout << "Parameter updates: "
                  << model.get_updates_completed()
                  << '\n';

        std::cout << "Best epoch: "
                  << model.get_best_epoch()
                  << '\n';

        std::cout << "Best loss: "
                  << model.get_best_loss()
                  << '\n';

        std::cout << "Accuracy: "
                  << accuracy << '\n';

        std::cout << "Loading time: "
                  << load_time << " seconds\n";

        std::cout << "Training time: "
                  << training_time << " seconds\n";

        std::cout << "Prediction time: "
                  << prediction_time << " seconds\n";

        std::cout << std::setprecision(4);

        std::cout << "\nMemory statistics:\n";

        std::cout << "Initial memory: "
                  << initial.current << " MiB\n";

        std::cout << "Initial peak: "
                  << initial.peak << " MiB\n";

        std::cout << "Loaded memory: "
                  << loaded.current << " MiB\n";

        std::cout << "Loaded peak: "
                  << loaded.peak << " MiB\n";

        std::cout << "Trained memory: "
                  << trained.current << " MiB\n";

        std::cout << "Trained peak: "
                  << trained.peak << " MiB\n";

        std::cout << "Predicted memory: "
                  << predicted.current << " MiB\n";

        std::cout << "Peak memory: "
                  << predicted.peak << " MiB\n";

        double throughput =
            static_cast<double>(val.y.size())
            / prediction_time;

        std::cout << std::setprecision(2);

        std::cout << "Prediction throughput: "
                  << throughput
                  << " samples/second\n";

        std::cout << "\nC++ benchmark PASSED\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}