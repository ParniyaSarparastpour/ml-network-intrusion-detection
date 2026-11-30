#include "shared_orders.hpp"

#include <stdexcept>
#include <limits>

static std::uint64_t read_uint64(
    std::ifstream& file
)
{
    unsigned char bytes[8];

    if (!file.read(
        reinterpret_cast<char*>(bytes), 8))
    {
        throw std::runtime_error(
            "Cannot read order header"
        );
    }

    std::uint64_t value = 0;

    for (int i = 0; i < 8; ++i)
    {
        value |=
            static_cast<std::uint64_t>(bytes[i])
            << (8 * i);
    }

    return value;
}


SharedOrders::SharedOrders(
    const std::string& path
)
    : file(path, std::ios::binary),
      epochs(0),
      samples(0),
      epochs_read(0)
{
    if (!file)
    {
        throw std::runtime_error(
            "Cannot open shared order file"
        );
    }

    std::uint16_t endian_check = 1;

    if (*reinterpret_cast<unsigned char*>(
        &endian_check) != 1)
    {
        throw std::runtime_error(
            "Unsupported byte order"
        );
    }

    file.seekg(0, std::ios::end);

    std::streamoff file_size = file.tellg();

    if (file_size < 16)
    {
        throw std::runtime_error(
            "Invalid order file size"
        );
    }

    file.seekg(0, std::ios::beg);

    std::uint64_t epoch_count =
        read_uint64(file);

    std::uint64_t sample_count =
        read_uint64(file);

    if (epoch_count == 0
        || sample_count == 0
        || epoch_count >
           std::numeric_limits<std::size_t>::max()
        || sample_count >
           std::numeric_limits<std::uint32_t>::max()
        || sample_count >
           std::numeric_limits<std::size_t>::max()
           / sizeof(std::uint32_t))
    {
        throw std::runtime_error(
            "Invalid order dimensions"
        );
    }

    std::uint64_t epoch_bytes =
        sample_count * sizeof(std::uint32_t);

    if (epoch_bytes >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::streamsize>::max()
        ))
    {
        throw std::runtime_error(
            "Order is too large"
        );
    }

    if (epoch_count >
        (std::numeric_limits<std::uint64_t>::max()
        - 16) / epoch_bytes)
    {
        throw std::runtime_error(
            "Order size overflow"
        );
    }

    std::uint64_t expected_size =
        16 + epoch_count * epoch_bytes;

    if (static_cast<std::uint64_t>(file_size)
        != expected_size)
    {
        throw std::runtime_error(
            "Incorrect order file size"
        );
    }

    epochs = static_cast<std::size_t>(
        epoch_count
    );

    samples = static_cast<std::size_t>(
        sample_count
    );
}


std::size_t SharedOrders::get_epochs() const
{
    return epochs;
}


std::size_t SharedOrders::get_samples() const
{
    return samples;
}


std::size_t SharedOrders::get_epochs_read() const
{
    return epochs_read;
}


void SharedOrders::read_next(
    std::vector<std::uint32_t>& indices
)
{
    if (epochs_read >= epochs)
    {
        throw std::out_of_range(
            "No remaining training orders"
        );
    }

    indices.resize(samples);

    std::streamsize bytes =
        static_cast<std::streamsize>(
            samples * sizeof(std::uint32_t)
        );

    if (!file.read(
        reinterpret_cast<char*>(indices.data()),
        bytes))
    {
        throw std::runtime_error(
            "Cannot read training order"
        );
    }

    ++epochs_read;
}


void SharedOrders::reset()
{
    file.clear();

    file.seekg(16, std::ios::beg);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot reset order file"
        );
    }

    epochs_read = 0;
}