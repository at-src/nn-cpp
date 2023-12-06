#include <vector>
#include <memory>
#include <iostream>
#include "layers.cpp"
#include "losses.cpp"

class NeuralNet {
private:
    std::vector<std::unique_ptr<Layer>> layers;
    
public:
    NeuralNet() = default;
    
    void add_layer(Layer* layer) {
        layers.emplace_back(layer);
    }
    
    std::vector<double> forward_pass(const std::vector<double>& input) {
        std::vector<double> data = input;
        for (auto& layer : layers) {
            data = layer->forward(data);
        }
        return data;
    }
    
    void backward_pass(const std::vector<double>& error, double lr) {
        std::vector<double> grad = error;
        for (int i = layers.size() - 1; i >= 0; i--) {
            grad = layers[i]->backward(grad, lr);
        }
    }
    
    std::vector<double> predict(const std::vector<double>& input) {
        return forward_pass(input);
    }
    
    double train_single(const std::vector<double>& input, 
                       const std::vector<double>& target,
                       double learning_rate,
                       bool use_bce = true) {
        auto output = forward_pass(input);
        Loss loss = use_bce ? compute_bce(output, target) : compute_mse(output, target);
        backward_pass(loss.gradient, learning_rate);
        return loss.value;
    }
    
    void train(const std::vector<std::vector<double>>& X,
               const std::vector<std::vector<double>>& y,
               int epochs,
               double learning_rate,
               bool use_bce = true,
               bool verbose = true) {
        for (int epoch = 0; epoch < epochs; epoch++) {
            double total_loss = 0.0;
            
            for (size_t i = 0; i < X.size(); i++) {
                double loss = train_single(X[i], y[i], learning_rate, use_bce);
                total_loss += loss;
            }
            
            total_loss /= X.size();
            
            if (verbose && epoch % 1000 == 0) {
                std::cout << "epoch " << epoch << " loss " << total_loss << std::endl;
            }
        }
    }
    
    std::vector<std::vector<double>> batch_predict(const std::vector<std::vector<double>>& inputs) {
        std::vector<std::vector<double>> outputs;
        outputs.reserve(inputs.size());
        
        for (const auto& input : inputs) {
            outputs.push_back(predict(input));
        }
        
        return outputs;
    }
    
    double evaluate(const std::vector<std::vector<double>>& X,
                   const std::vector<std::vector<double>>& y,
                   bool use_bce = true) {
        double total_loss = 0.0;
        
        for (size_t i = 0; i < X.size(); i++) {
            auto output = forward_pass(X[i]);
            Loss loss = use_bce ? compute_bce(output, y[i]) : compute_mse(output, y[i]);
            total_loss += loss.value;
        }
        
        return total_loss / X.size();
    }
};
