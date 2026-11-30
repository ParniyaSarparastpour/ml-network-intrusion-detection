#include "dataset.hpp"
#include <fstream>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cmath>
#include <utility>

static_assert(sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559);

static std::uint64_t read_uint64(
    std::ifstream& file
)
{
    unsigned char bytes[8];

    if (!file.read(
        reinterpret_cast<char*>(bytes), 8))
    {
        throw std::runtime_error(
            "Cannot read binary header"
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


static std::uint64_t get_file_size(
    std::ifstream& file
)
{
    file.seekg(0, std::ios::end);

    std::streamoff size = file.tellg();

    if (size < 0)
    {
        throw std::runtime_error(
            "Cannot determine file size"
        );
    }

    file.seekg(0, std::ios::beg);

    return static_cast<std::uint64_t>(size);
}


Matrix load_features(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot open feature file: " + path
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

    std::uint64_t file_size = get_file_size(file);

    std::uint64_t rows = read_uint64(file);
    std::uint64_t cols = read_uint64(file);

    if (rows == 0 || cols == 0)
    {
        throw std::runtime_error(
            "Invalid feature dimensions"
        );
    }

    if (rows >
        std::numeric_limits<std::uint64_t>::max()
        / cols)
    {
        throw std::runtime_error(
            "Feature count overflow"
        );
    }

    std::uint64_t elements = rows * cols;

    if (elements >
        (std::numeric_limits<std::uint64_t>::max()
        - 16) / sizeof(double))
    {
        throw std::runtime_error(
            "Feature size overflow"
        );
    }

    std::uint64_t expected_size =
        16 + elements * sizeof(double);

    if (file_size != expected_size)
    {
        throw std::runtime_error(
            "Incorrect feature file size"
        );
    }

    if (elements >
        std::numeric_limits<std::size_t>::max()
        / sizeof(double)
        || expected_size - 16 >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::streamsize>::max()
        ))
    {
        throw std::runtime_error(
            "Feature file is too large"
        );
    }

    Matrix X(
        static_cast<std::size_t>(rows),
        static_cast<std::size_t>(cols)
    );

    std::streamsize bytes =
        static_cast<std::streamsize>(
            elements * sizeof(double)
        );

    if (!file.read(
        reinterpret_cast<char*>(X.raw_data()),
        bytes))
    {
        throw std::runtime_error(
            "Cannot read feature values"
        );
    }

    const double* data = X.raw_data();

    for (std::size_t i = 0; i < X.size(); ++i)
    {
        if (!std::isfinite(data[i]))
        {
            throw std::runtime_error(
                "Non-finite feature value"
            );
        }
    }

    return X;
}


std::vector<double> load_labels(
    const std::string& path
)
{
    std::ifstream file(path, std::ios::binary);

    if (!file)
    {
        throw std::runtime_error(
            "Cannot open label file: " + path
        );
    }

    std::uint64_t file_size = get_file_size(file);

    std::uint64_t count = read_uint64(file);

    if (count == 0
        || file_size < 8
        || count != file_size - 8)
    {
        throw std::runtime_error(
            "Incorrect label file size"
        );
    }

    if (count >
        std::numeric_limits<std::size_t>::max()
        / sizeof(double)
        || count >
        static_cast<std::uint64_t>(
            std::numeric_limits<std::streamsize>::max()
        ))
    {
        throw std::runtime_error(
            "Label file is too large"
        );
    }

    std::vector<unsigned char> raw_labels(
        static_cast<std::size_t>(count)
    );

    if (!file.read(
        reinterpret_cast<char*>(raw_labels.data()),
        static_cast<std::streamsize>(count)))
    {
        throw std::runtime_error(
            "Cannot read labels"
        );
    }

    std::vector<double> y(raw_labels.size());

    for (std::size_t i = 0; i < raw_labels.size(); ++i)
    {
        if (raw_labels[i] > 1)
        {
            throw std::runtime_error(
                "Invalid binary label"
            );
        }

        y[i] = static_cast<double>(raw_labels[i]);
    }

    return y;
}


Dataset load_dataset(
    const std::string& feature_path,
    const std::string& label_path
)
{
    Matrix X = load_features(feature_path);

    std::vector<double> y = load_labels(label_path);

    if (X.get_rows() != y.size())
    {
        throw std::runtime_error(
            "Feature and label count mismatch"
        );
    }

    return Dataset{
        std::move(X),
        std::move(y)
    };
}
