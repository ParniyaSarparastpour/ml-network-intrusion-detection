#ifndef DATASET_HPP
#define DATASET_HPP

#include "matrix.hpp"
#include <string>
#include <vector>

struct Dataset
{
    Matrix X;
    std::vector<double> y;
};

Matrix load_features(const std::string& path);

std::vector<double> load_labels(
    const std::string& path
);

Dataset load_dataset(
    const std::string& feature_path,
    const std::string& label_path
);

#endif