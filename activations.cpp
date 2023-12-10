#include <vector>
#include <cmath>
#include <algorithm>

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoid_derivative(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

double relu(double x) {
    return x > 0.0 ? x : 0.0;
}

double relu_derivative(double x) {
    return x > 0.0 ? 1.0 : 0.0;
}

double tanh_activation(double x) {
    return std::tanh(x);
}

double tanh_derivative(double x) {
    double t = std::tanh(x);
    return 1.0 - t * t;
}

double leaky_relu(double x, double alpha = 0.01) {
    return x > 0.0 ? x : alpha * x;
}

double leaky_relu_derivative(double x, double alpha = 0.01) {
    return x > 0.0 ? 1.0 : alpha;
}

double linear_activation(double x) {
    return x;
}

double linear_derivative(double x) {
    (void)x;
    return 1.0;
}

std::vector<double> apply_sigmoid(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(sigmoid(val));
    }
    return result;
}

std::vector<double> apply_sigmoid_derivative(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(sigmoid_derivative(val));
    }
    return result;
}

std::vector<double> apply_relu(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(relu(val));
    }
    return result;
}

std::vector<double> apply_relu_derivative(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(relu_derivative(val));
    }
    return result;
}

std::vector<double> apply_tanh(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(tanh_activation(val));
    }
    return result;
}

std::vector<double> apply_tanh_derivative(const std::vector<double>& v) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(tanh_derivative(val));
    }
    return result;
}

std::vector<double> apply_leaky_relu(const std::vector<double>& v, double alpha = 0.01) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(leaky_relu(val, alpha));
    }
    return result;
}

std::vector<double> apply_leaky_relu_derivative(const std::vector<double>& v, double alpha = 0.01) {
    std::vector<double> result;
    result.reserve(v.size());
    for (double val : v) {
        result.push_back(leaky_relu_derivative(val, alpha));
    }
    return result;
}
