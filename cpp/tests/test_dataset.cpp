#include <iostream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <string>
#include "dataset.hpp"

bool check_dataset(
    const std::string& split,
    std::size_t expected_rows,
    std::size_t expected_benign,
    std::size_t expected_attack
)
{
    std::string directory =
        "../data/processed/cpp/";

    auto start =
        std::chrono::steady_clock::now();

    Dataset dataset = load_dataset(
        directory + "X_" + split + ".bin",
        directory + "y_" + split + ".bin"
    );

    auto end =
        std::chrono::steady_clock::now();

    double seconds =
        std::chrono::duration<double>(
            end - start
        ).count();

    std::size_t benign = 0;
    std::size_t attack = 0;

    for (double label : dataset.y)
    {
        if (label == 0.0)
        {
            ++benign;
        }
        else if (label == 1.0)
        {
            ++attack;
        }
    }

    std::cout << "\nSplit: " << split << '\n';

    std::cout << "Rows: "
              << dataset.X.get_rows() << '\n';

    std::cout << "Columns: "
              << dataset.X.get_cols() << '\n';

    std::cout << "Labels: "
              << dataset.y.size() << '\n';

    std::cout << "Benign: " << benign << '\n';

    std::cout << "Attack: " << attack << '\n';

    double memory_mib =
        static_cast<double>(dataset.X.size())
        * sizeof(double) / (1024.0 * 1024.0);

    std::cout << std::fixed
              << std::setprecision(4);

    std::cout << "Feature memory (MiB): "
              << memory_mib << '\n';

    std::cout << "Loading time (seconds): "
              << seconds << '\n';

    std::cout << std::scientific
              << std::setprecision(17);

    std::cout << "\nFirst row, first 5 features:\n";

    for (std::size_t j = 0; j < 5; ++j)
    {
        std::cout << dataset.X(0, j) << '\n';
    }

    std::cout << "First label: "
              << dataset.y.front() << '\n';

    std::cout << "\nLast row, first 5 features:\n";

    for (std::size_t j = 0; j < 5; ++j)
    {
        std::cout << dataset.X(
            dataset.X.get_rows() - 1, j
        ) << '\n';
    }

    std::cout << "Last label: "
              << dataset.y.back() << '\n';

    bool passed =
        dataset.X.get_rows() == expected_rows
        && dataset.X.get_cols() == 69
        && dataset.y.size() == expected_rows
        && benign == expected_benign
        && attack == expected_attack;

    std::cout << "\nDataset check: "
              << (passed ? "PASSED" : "FAILED")
              << '\n';

    return passed;
}


int main()
{
    try
    {
        bool train_ok = check_dataset(
            "train",
            1207247,
            703408,
            503839
        );

        bool val_ok = check_dataset(
            "val",
            258696,
            150730,
            107966
        );

        if (train_ok && val_ok)
        {
            std::cout
                << "\nDataset loading test PASSED\n";

            return 0;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }

    std::cout << "\nDataset loading test FAILED\n";

    return 1;
}