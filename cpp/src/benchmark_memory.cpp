#define NOMINMAX

#include <windows.h>
#include <psapi.h>

#include <iostream>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

#include "dataset.hpp"
#include "logistic_regression.hpp"

struct MemoryInfo
{
    double current_mib;
    double peak_mib;
};


MemoryInfo get_memory_info()
{
    PROCESS_MEMORY_COUNTERS counters{};

    counters.cb = sizeof(counters);

    if (!GetProcessMemoryInfo(
        GetCurrentProcess(),
        &counters,
        sizeof(counters)))
    {
        throw std::runtime_error(
            "Cannot obtain process memory information"
        );
    }

    double mib = 1024.0 * 1024.0;

    return {
        static_cast<double>(
            counters.WorkingSetSize
        ) / mib,

        static_cast<double>(
            counters.PeakWorkingSetSize
        ) / mib
    };
}


void print_memory(
    const std::string& stage,
    const MemoryInfo& info
)
{
    std::cout << "\nStage: " << stage << '\n';

    std::cout << "Current memory: "
              << info.current_mib
              << " MiB\n";

    std::cout << "Peak memory: "
              << info.peak_mib
              << " MiB\n";
}


int main()
{
    try
    {
        std::cout << std::fixed
                  << std::setprecision(4);

        MemoryInfo initial = get_memory_info();

        print_memory("Initial", initial);

        std::string directory =
            "../data/processed/cpp/";

        Dataset train = load_dataset(
            directory + "X_train.bin",
            directory + "y_train.bin"
        );

        Dataset val = load_dataset(
            directory + "X_val.bin",
            directory + "y_val.bin"
        );

        MemoryInfo loaded = get_memory_info();

        print_memory("After loading", loaded);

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

        auto start =
            std::chrono::steady_clock::now();

        model.fit(
            train.X,
            train.y,
            &val.X,
            &val.y
        );

        auto end =
            std::chrono::steady_clock::now();

        double training_time =
            std::chrono::duration<double>(
                end - start
            ).count();

        MemoryInfo trained = get_memory_info();

        print_memory("After training", trained);

        auto probabilities =
            model.predict_proba(val.X);

        MemoryInfo predicted = get_memory_info();

        print_memory("After prediction", predicted);

        double peak_increase =
            predicted.peak_mib
            - initial.current_mib;

        std::cout << "\nPeak increase from baseline: "
                  << peak_increase
                  << " MiB\n";

        std::cout << "Training time: "
                  << training_time
                  << " seconds\n";

        std::cout << "Completed epochs: "
                  << model.get_epochs_completed()
                  << '\n';

        std::cout << "Prediction count: "
                  << probabilities.size()
                  << '\n';

        std::string output_path =
            "../results/metrics/"
            "cpp_logistic_regression_memory.csv";

        std::ofstream output(output_path);

        if (!output)
        {
            throw std::runtime_error(
                "Cannot create memory report"
            );
        }

        output << std::setprecision(17);

        output << "stage,current_mib,peak_mib\n";

        output << "initial,"
               << initial.current_mib << ','
               << initial.peak_mib << '\n';

        output << "loaded,"
               << loaded.current_mib << ','
               << loaded.peak_mib << '\n';

        output << "trained,"
               << trained.current_mib << ','
               << trained.peak_mib << '\n';

        output << "predicted,"
               << predicted.current_mib << ','
               << predicted.peak_mib << '\n';

        output.close();

        if (!output)
        {
            throw std::runtime_error(
                "Memory report writing failed"
            );
        }

        std::cout
            << "\nMemory benchmark completed successfully\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}