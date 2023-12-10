#include <iostream>
#include <vector>
#include <iomanip>
#include "network.cpp"

int main() {
    std::cout << "neural network demo" << std::endl << std::endl;
    
    std::cout << "=== test 1: xor classification ===" << std::endl;
    {
        NeuralNet model;
        model.add_layer(new DenseLayer(2, 4));
        model.add_layer(new ReLULayer());
        model.add_layer(new DenseLayer(4, 1));
        
        std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        std::vector<std::vector<double>> y = {{0}, {1}, {1}, {0}};
        
        for (int epoch = 0; epoch < 5000; epoch++) {
            double total_loss = 0.0;
            for (size_t i = 0; i < X.size(); i++) {
                auto logits = model.predict(X[i]);
                auto preds = apply_sigmoid(logits);
                Loss loss = compute_bce(preds, y[i]);
                total_loss += loss.value;
                model.backward_pass(loss.gradient, 0.1);
            }
            if (epoch % 1000 == 0) {
                std::cout << "epoch " << epoch << " loss " << total_loss / X.size() << std::endl;
            }
        }
        
        std::cout << std::fixed << std::setprecision(6);
        for (const auto& input : X) {
            auto logit = model.predict(input);
            auto output = apply_sigmoid(logit);
            std::cout << (int)input[0] << " " << (int)input[1] << " -> " << output[0] << std::endl;
        }
    }
    
    std::cout << std::endl << "=== test 2: and gate ===" << std::endl;
    {
        NeuralNet model;
        model.add_layer(new DenseLayer(2, 3));
        model.add_layer(new TanhLayer());
        model.add_layer(new DenseLayer(3, 1));
        
        std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        std::vector<std::vector<double>> y = {{0}, {0}, {0}, {1}};
        
        for (int epoch = 0; epoch < 3000; epoch++) {
            double total = 0.0;
            for (size_t i = 0; i < X.size(); i++) {
                auto out = model.predict(X[i]);
                auto sig = apply_sigmoid(out);
                Loss l = compute_bce(sig, y[i]);
                total += l.value;
                model.backward_pass(l.gradient, 0.1);
            }
            if (epoch % 1000 == 0) {
                std::cout << "epoch " << epoch << " loss " << total / X.size() << std::endl;
            }
        }
        
        std::cout << std::fixed << std::setprecision(6);
        for (const auto& input : X) {
            auto out = model.predict(input);
            auto sig = apply_sigmoid(out);
            std::cout << (int)input[0] << " " << (int)input[1] << " -> " << sig[0] << std::endl;
        }
    }
    
    std::cout << std::endl << "=== test 3: or gate ===" << std::endl;
    {
        NeuralNet model;
        model.add_layer(new DenseLayer(2, 2));
        model.add_layer(new LeakyReLULayer(0.01));
        model.add_layer(new DenseLayer(2, 1));
        
        std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        std::vector<std::vector<double>> y = {{0}, {1}, {1}, {1}};
        
        for (int epoch = 0; epoch < 2000; epoch++) {
            double total = 0.0;
            for (size_t i = 0; i < X.size(); i++) {
                auto out = model.predict(X[i]);
                auto sig = apply_sigmoid(out);
                Loss l = compute_bce(sig, y[i]);
                total += l.value;
                model.backward_pass(l.gradient, 0.15);
            }
            if (epoch % 500 == 0) {
                std::cout << "epoch " << epoch << " loss " << total / X.size() << std::endl;
            }
        }
        
        std::cout << std::fixed << std::setprecision(6);
        for (const auto& input : X) {
            auto out = model.predict(input);
            auto sig = apply_sigmoid(out);
            std::cout << (int)input[0] << " " << (int)input[1] << " -> " << sig[0] << std::endl;
        }
    }
    
    return 0;
}
