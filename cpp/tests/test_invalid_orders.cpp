#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <cstdio>

#include "shared_orders.hpp"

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


void write_order_file(
    const std::string& path,
    std::uint64_t epochs,
    std::uint64_t samples,
    const std::vector<std::uint32_t>& indices
)
{
    std::ofstream file(
        path, std::ios::binary
    );

    if (!file)
    {
        throw std::runtime_error(
            "Cannot create test file"
        );
    }

    write_uint64(file, epochs);
    write_uint64(file, samples);

    for (std::uint32_t index : indices)
    {
        for (int i = 0; i < 4; ++i)
        {
            unsigned char byte =
                static_cast<unsigned char>(
                    (index >> (8 * i)) & 0xff
                );

            file.write(
                reinterpret_cast<const char*>(&byte),
                1
            );
        }
    }

    file.close();

    if (!file)
    {
        throw std::runtime_error(
            "Cannot write test file"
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
    const std::string path =
        "invalid_orders_test.bin";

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

    check("Missing order file", []()
    {
        SharedOrders orders(
            "nonexistent_orders_test.bin"
        );
    });

    {
        std::ofstream file(
            path, std::ios::binary
        );
    }

    check("Empty order file", [&]()
    {
        SharedOrders orders(path);
    });

    write_order_file(path, 0, 3, {});

    check("Zero epochs", [&]()
    {
        SharedOrders orders(path);
    });

    write_order_file(path, 1, 0, {});

    check("Zero samples", [&]()
    {
        SharedOrders orders(path);
    });

    write_order_file(path, 1, 3, {0, 1});

    check("Truncated order file", [&]()
    {
        SharedOrders orders(path);
    });

    write_order_file(path, 1, 2, {0, 1, 2});

    check("Extra order data", [&]()
    {
        SharedOrders orders(path);
    });

    write_order_file(path, 1, 3, {2, 0, 1});

    check("Reading beyond last epoch", [&]()
    {
        SharedOrders orders(path);

        std::vector<std::uint32_t> indices;

        orders.read_next(indices);

        orders.read_next(indices);
    });

    std::remove(path.c_str());

    std::cout << "\nPassed tests: "
              << passed << '/'
              << total << '\n';

    if (passed == total)
    {
        std::cout
            << "Invalid order tests PASSED\n";

        return 0;
    }

    return 1;
}