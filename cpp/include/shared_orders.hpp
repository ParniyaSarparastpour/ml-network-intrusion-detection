#ifndef SHARED_ORDERS_HPP
#define SHARED_ORDERS_HPP

#include <fstream>
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

class SharedOrders
{
private:
    std::ifstream file;

    std::size_t epochs;
    std::size_t samples;

    std::size_t epochs_read;

public:
    explicit SharedOrders(
        const std::string& path
    );

    std::size_t get_epochs() const;

    std::size_t get_samples() const;

    std::size_t get_epochs_read() const;

    void read_next(
        std::vector<std::uint32_t>& indices
    );

    void reset();
};

#endif