#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <limits>
#include <cstdio>

#include "dataset.hpp"

void write_uint64(
    std::ofstream& file,
    std::uint64_t value
)
{
    for (int i = 0; i < 8; ++i)
    {
        unsigned char byte =
            static_cast<unsigned char>(
                (value >> (8 * i)) & 0xff
            );

        file.write(
            reinterpret_cast<const char*>(&byte),
            1
        );
    }
}


void write_features(
    const std::string& path,
    std::uint64_t rows,
    std::uint64_t cols,
    const std::vector<double>& values
)
{
    std::ofstream file(
        path, std::ios::binary
    );

    if (!file)
    {
        throw std::runtime_error(
            "Cannot create feature file"
        );
    }

    write_uint64(file, rows);
    write_uint64(file, cols);

    for (double value : values)
    {
        file.write(
            reinterpret_cast<const char*>(&value),
            sizeof(double)
        );
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Cannot write feature file"
        );
    }
}


void write_labels(
    const std::string& path,
    std::uint64_t count,
    const std::vector<std::uint8_t>& values
)
{
    std::ofstream file(
        path, std::ios::binary
    );

    if (!file)
    {
        throw std::runtime_error(
            "Cannot create label file"
        );
    }

    write_uint64(file, count);

    for (std::uint8_t value : values)
    {
        file.write(
            reinterpret_cast<const char*>(&value),
            sizeof(value)
        );
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Cannot write label file"
        );
    }
}


bool expect_error(
    const std::string& name,
    const std::function<void()>& action
)
{
    try
    {
        action();
    }
    catch (const std::exception&)
    {
        std::cout << name << ": PASSED\n";

        return true;
    }

    std::cout << name << ": FAILED\n";

    return false;
}


int main()
{
    try
    {
        const std::string feature_path =
            "invalid_features_test.bin";

        const std::string label_path =
            "invalid_labels_test.bin";

        int passed = 0;
        int total = 0;

        auto check = [&](
            const std::string& name,
            const std::function<void()>& action
        )
        {
            ++total;

            if (expect_error(name, action))
            {
                ++passed;
            }
        };

        check("Missing feature file", []()
        {
            load_features(
                "nonexistent_features_test.bin"
            );
        });

        check("Missing label file", []()
        {
            load_labels(
                "nonexistent_labels_test.bin"
            );
        });

        {
            std::ofstream file(
                feature_path, std::ios::binary
            );
        }

        check("Empty feature file", [&]()
        {
            load_features(feature_path);
        });

        {
            std::ofstream file(
                feature_path, std::ios::binary
            );

            write_uint64(file, 3);
        }

        check("Incomplete feature header", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 0, 3, {}
        );

        check("Zero rows", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 3, 0, {}
        );

        check("Zero columns", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 2, 2,
            {1.0, 2.0, 3.0}
        );

        check("Truncated feature data", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 1, 2,
            {1.0, 2.0, 3.0}
        );

        check("Extra feature data", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 1, 2,
            {
                1.0,
                std::numeric_limits<double>::infinity()
            }
        );

        check("Infinite feature", [&]()
        {
            load_features(feature_path);
        });

        write_features(
            feature_path, 1, 2,
            {
                1.0,
                std::numeric_limits<double>::quiet_NaN()
            }
        );

        check("NaN feature", [&]()
        {
            load_features(feature_path);
        });

        {
            std::ofstream file(
                label_path, std::ios::binary
            );
        }

        check("Empty label file", [&]()
        {
            load_labels(label_path);
        });

        write_labels(label_path, 0, {});

        check("Zero labels", [&]()
        {
            load_labels(label_path);
        });

        write_labels(
            label_path, 3, {0, 1}
        );

        check("Truncated label data", [&]()
        {
            load_labels(label_path);
        });

        write_labels(
            label_path, 2, {0, 1, 0}
        );

        check("Extra label data", [&]()
        {
            load_labels(label_path);
        });

        write_labels(
            label_path, 3, {0, 2, 1}
        );

        check("Invalid class label", [&]()
        {
            load_labels(label_path);
        });

        write_features(
            feature_path, 2, 2,
            {1.0, 2.0, 3.0, 4.0}
        );

        write_labels(
            label_path, 3, {0, 1, 0}
        );

        check("Feature-label count mismatch", [&]()
        {
            load_dataset(
                feature_path, label_path
            );
        });

        write_labels(
            label_path, 2, {0, 1}
        );

        Dataset dataset = load_dataset(
            feature_path, label_path
        );

        bool valid_dataset =
            dataset.X.get_rows() == 2
            && dataset.X.get_cols() == 2
            && dataset.X(0, 0) == 1.0
            && dataset.X(0, 1) == 2.0
            && dataset.X(1, 0) == 3.0
            && dataset.X(1, 1) == 4.0
            && dataset.y.size() == 2
            && dataset.y[0] == 0.0
            && dataset.y[1] == 1.0;

        ++total;

        if (valid_dataset)
        {
            ++passed;
        }

        std::cout << "Valid synthetic dataset: "
                  << (valid_dataset ? "PASSED" : "FAILED")
                  << '\n';

        std::remove(feature_path.c_str());
        std::remove(label_path.c_str());

        std::cout << "\nPassed tests: "
                  << passed << '/'
                  << total << '\n';

        if (passed == total)
        {
            std::cout
                << "Dataset validation tests PASSED\n";

            return 0;
        }

        return 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}