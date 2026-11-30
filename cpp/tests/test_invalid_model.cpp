#include <iostream>
#include <fstream>
#include <string>
#include <stdexcept>
#include <functional>
#include <cstdio>
#include <limits>

#include "saved_model.hpp"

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


void write_file(
    const std::string& path,
    const std::string& content
)
{
    std::ofstream file(path);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot create test file"
        );
    }

    file << content;

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Cannot write test file"
        );
    }
}


int main()
{
    const std::string path =
        "invalid_model_test.txt";

    int passed = 0;
    int total = 0;

    auto check = [&](const std::string& name,
                     const std::function<void()>& action)
    {
        ++total;

        if (expect_error(name, action))
        {
            ++passed;
        }
    };

    check("Missing model file", []()
    {
        SavedModel::load(
            "nonexistent_model_test.txt"
        );
    });

    write_file(path, "");

    check("Empty model file", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "UNKNOWN_FORMAT\n3\n0\n0.5\n1\n2\n3\n"
    );

    check("Invalid model version", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n0\n0\n0.5\n"
    );

    check("Zero weights", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n1000001\n0\n0.5\n"
    );

    check("Excessive weight count", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n3\n0\n0.5\n1\n2\n"
    );

    check("Missing weight", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n2\n0\n0.5\n1\nabc\n"
    );

    check("Invalid weight value", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n2\n0\n1.5\n1\n2\n"
    );

    check("Invalid threshold", [&]()
    {
        SavedModel::load(path);
    });

    write_file(
        path,
        "ML_IDS_LR_V1\n2\n0\n0.5\n1\n2\n3\n"
    );

    check("Unexpected extra data", [&]()
    {
        SavedModel::load(path);
    });

    check("Infinite weight", []()
    {
        SavedModel model(
            {
                1.0,
                std::numeric_limits<double>::infinity()
            },
            0.0
        );
    });

    check("Incorrect feature count", []()
    {
        SavedModel model(
            {1.0, 2.0, 3.0},
            0.0
        );

        Matrix X(2, 2);

        model.predict_proba(X);
    });

    check("Non-finite input", []()
    {
        SavedModel model(
            {1.0, 2.0},
            0.0
        );

        Matrix X(1, 2);

        X(0, 0) =
            std::numeric_limits<double>::infinity();

        model.predict_proba(X);
    });

    std::remove(path.c_str());

    std::cout << "\nPassed tests: "
              << passed << '/'
              << total << '\n';

    if (passed == total)
    {
        std::cout
            << "Invalid model tests PASSED\n";

        return 0;
    }

    return 1;
}