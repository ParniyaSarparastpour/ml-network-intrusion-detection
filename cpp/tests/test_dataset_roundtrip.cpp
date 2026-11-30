#include <iostream>
#include <fstream>
#include <string>
#include <stdexcept>
#include "dataset.hpp"

void export_loaded_data(const std::string& split)
{
    std::string directory =
        "../data/processed/cpp/";

    Dataset dataset = load_dataset(
        directory + "X_" + split + ".bin",
        directory + "y_" + split + ".bin"
    );

    std::string feature_path =
        directory + "X_" + split + "_roundtrip.bin";

    std::string label_path =
        directory + "y_" + split + "_roundtrip.bin";

    std::ofstream feature_file(
        feature_path,
        std::ios::binary
    );

    if (!feature_file)
    {
        throw std::runtime_error(
            "Cannot create feature output"
        );
    }

    std::streamsize bytes =
        static_cast<std::streamsize>(
            dataset.X.size() * sizeof(double)
        );

    feature_file.write(
        reinterpret_cast<const char*>(
            dataset.X.raw_data()
        ),
        bytes
    );

    feature_file.close();

    if (!feature_file)
    {
        throw std::runtime_error(
            "Feature writing failed"
        );
    }

    std::ofstream label_file(
        label_path,
        std::ios::binary
    );

    if (!label_file)
    {
        throw std::runtime_error(
            "Cannot create label output"
        );
    }

    for (double label : dataset.y)
    {
        unsigned char value =
            static_cast<unsigned char>(label);

        label_file.write(
            reinterpret_cast<const char*>(&value),
            1
        );
    }

    label_file.close();

    if (!label_file)
    {
        throw std::runtime_error(
            "Label writing failed"
        );
    }

    std::cout << "\nSplit: " << split << '\n';

    std::cout << "Exported features: "
              << dataset.X.size() << '\n';

    std::cout << "Exported labels: "
              << dataset.y.size() << '\n';

    std::cout << "Roundtrip export: PASSED\n";
}


int main()
{
    try
    {
        export_loaded_data("train");

        export_loaded_data("val");

        std::cout
            << "\nAll roundtrip exports completed\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';

        return 1;
    }
}