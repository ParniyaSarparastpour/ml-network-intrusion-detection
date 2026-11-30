#ifndef SAVED_MODEL_HPP
#define SAVED_MODEL_HPP

#include <vector>
#include <string>
#include "matrix.hpp"

class SavedModel
{
private:
    std::vector<double> weights;
    double bias;
    double threshold;

public:
    SavedModel(
        const std::vector<double>& weights,
        double bias,
        double threshold = 0.5
    );

    void save(const std::string& path) const;

    static SavedModel load(
        const std::string& path
    );

    std::vector<double> predict_proba(
        const Matrix& X
    ) const;

    std::vector<int> predict(
        const Matrix& X
    ) const;

    const std::vector<double>& get_weights() const;

    double get_bias() const;

    double get_threshold() const;
};

#endif
