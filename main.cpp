#include <iostream>
#include <vector>
#include <iomanip>
#include "network.cpp"

int main() {
    NeuralNet model;
    model.add_layer(new DenseLayer(2, 4));
    model.add_layer(new ReLULayer());
    model.add_layer(new DenseLayer(4, 1));
    
    std::vector<std::vector<double>> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    std::vector<std::vector<double>> y = {{0}, {1}, {1}, {0}};
    
    std::cout << "training xor" << std::endl;
    
    for (int epoch = 0; epoch < 5000; epoch++) {
        double total_loss = 0.0;
        for (size_t i = 0; i < X.size(); i++) {
            auto logits = model.predict(X[i]);
            auto preds = apply_sigmoid(logits);
            Loss loss = compute_bce(preds, y[i]);
            total_loss += loss.value;
            model.backward_pass(loss.gradient, 0.1);
        }
        if (epoch % 500 == 0) {
            std::cout << "epoch " << epoch << " loss " << total_loss / X.size() << std::endl;
        }
    }
    
    std::cout << std::endl << "results:";
    std::cout << std::fixed << std::setprecision(6);
    for (const auto& input : X) {
        auto logit = model.predict(input);
        auto output = apply_sigmoid(logit);
        int pred = output[0] > 0.5 ? 1 : 0;
        std::cout << "\n" << (int)input[0] << " " << (int)input[1] << " -> " << output[0];
    }
    std::cout << std::endl;
    
    return 0;
}
