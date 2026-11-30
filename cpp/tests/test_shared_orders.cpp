#include <iostream>
#include <vector>
#include <cstdint>
#include <string>
#include <stdexcept>

#include "shared_orders.hpp"

bool check_orders(
    const std::string& name,
    std::size_t expected_samples
)
{
    std::string path =
        "../data/processed/cpp/"
        "shared_orders_" + name + ".bin";

    SharedOrders orders(path);

    if (orders.get_epochs() != 100
        || orders.get_samples() != expected_samples)
    {
        throw std::runtime_error(
            "Unexpected order dimensions"
        );
    }

    std::vector<std::uint32_t> indices;

    std::vector<unsigned char> seen(
        expected_samples, 0
    );

    std::vector<std::uint32_t> first_order;

    std::cout << "\nExperiment: "
              << name << '\n';

    std::cout << "Epochs: "
              << orders.get_epochs() << '\n';

    std::cout << "Samples: "
              << orders.get_samples() << '\n';

    for (std::size_t epoch = 0;
         epoch < orders.get_epochs(); ++epoch)
    {
        orders.read_next(indices);

        for (auto& value : seen)
        {
            value = 0;
        }

        for (std::uint32_t index : indices)
        {
            if (index >= expected_samples)
            {
                throw std::runtime_error(
                    "Index out of range"
                );
            }

            if (seen[index] != 0)
            {
                throw std::runtime_error(
                    "Duplicate sample index"
                );
            }

            seen[index] = 1;
        }

        if (epoch == 0)
        {
            first_order = indices;

            std::cout << "First 10 indices:\n";

            for (std::size_t i = 0; i < 10; ++i)
            {
                std::cout << indices[i] << ' ';
            }

            std::cout << '\n';
        }

        if ((epoch + 1) % 20 == 0)
        {
            std::cout
                << "Verified epochs: "
                << epoch + 1 << "/100\n";
        }
    }

    bool all_read =
        orders.get_epochs_read() == 100;

    bool end_checked = false;

    try
    {
        orders.read_next(indices);
    }
    catch (const std::out_of_range&)
    {
        end_checked = true;
    }

    orders.reset();

    orders.read_next(indices);

    bool reset_ok =
        indices == first_order
        && orders.get_epochs_read() == 1;

    std::cout << std::boolalpha;

    std::cout << "All epochs verified: "
              << all_read << '\n';

    std::cout << "End-of-file protection: "
              << end_checked << '\n';

    std::cout << "Reset works: "
              << reset_ok << '\n';

    bool passed =
        all_read && end_checked && reset_ok;

    std::cout << "Order verification: "
              << (passed ? "PASSED" : "FAILED")
              << '\n';

    return passed;
}


int main()
{
    try
    {
        bool sample_ok =
            check_orders("sample", 100000);

        bool full_ok =
            check_orders("full", 1207247);

        if (sample_ok && full_ok)
        {
            std::cout
                << "\nShared orders test PASSED\n";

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