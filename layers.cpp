#include <vector>
#include <memory>
#include "activations.cpp"
#include "utils.cpp"

class Layer {
public:
    virtual ~Layer() = default;
    virtual std::vector<double> forward(const std::vector<double>& input) = 0;
    virtual std::vector<double> backward(const std::vector<double>& error, double lr) = 0;
};

class DenseLayer : public Layer {
private:
    std::vector<std::vector<double>> weights;
    std::vector<double> bias;
    std::vector<double> last_input;
    
public:
    DenseLayer(int in_size, int out_size) {
        weights = init_weights(out_size, in_size);
        bias = init_bias(out_size);
    }
    
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        std::vector<double> output;
        output.reserve(weights.size());
        
        for (const auto& w_row : weights) {
            double sum = dot_product(w_row, input);
            output.push_back(sum);
        }
        
        output = vector_add(output, bias);
        return output;
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        std::vector<double> input_grad(last_input.size(), 0.0);
        auto weights_t = matrix_transpose(weights);
        
        for (size_t i = 0; i < weights_t.size(); i++) {
            input_grad[i] = dot_product(weights_t[i], error);
        }
        
        for (size_t i = 0; i < weights.size(); i++) {
            for (size_t j = 0; j < weights[i].size(); j++) {
                weights[i][j] -= lr * error[i] * last_input[j];
            }
            bias[i] -= lr * error[i];
        }
        
        return input_grad;
    }
};

class ActivationLayer : public Layer {
protected:
    std::vector<double> last_input;
    
public:
    ActivationLayer() = default;
    virtual ~ActivationLayer() = default;
};

class SigmoidLayer : public ActivationLayer {
public:
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        return apply_sigmoid(input);
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        (void)lr;
        auto deriv = apply_sigmoid_derivative(last_input);
        return vector_multiply(error, deriv);
    }
};

class ReLULayer : public ActivationLayer {
public:
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        return apply_relu(input);
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        (void)lr;
        auto deriv = apply_relu_derivative(last_input);
        return vector_multiply(error, deriv);
    }
};

class TanhLayer : public ActivationLayer {
public:
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        return apply_tanh(input);
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        (void)lr;
        auto deriv = apply_tanh_derivative(last_input);
        return vector_multiply(error, deriv);
    }
};

class LeakyReLULayer : public ActivationLayer {
private:
    double alpha = 0.01;
    
public:
    LeakyReLULayer(double a = 0.01) : alpha(a) {}
    
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        return apply_leaky_relu(input, alpha);
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        (void)lr;
        auto deriv = apply_leaky_relu_derivative(last_input, alpha);
        return vector_multiply(error, deriv);
    }
};

class LinearLayer : public ActivationLayer {
public:
    std::vector<double> forward(const std::vector<double>& input) override {
        last_input = input;
        return input;
    }
    
    std::vector<double> backward(const std::vector<double>& error, double lr) override {
        (void)lr;
        return error;
    }
};
