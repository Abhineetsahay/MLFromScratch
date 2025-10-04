#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>

std::vector<std::vector<double>> trainingInputs = {
    {0, 0},
    {0, 1},
    {1, 0},
    {1, 1}};

std::vector<double> trainingOutputs = {0, 1, 1, 0};

std::vector<double> input(2);
std::vector<double> hidden(2);
std::vector<double> output(1);

double weights_input_hidden[2][2];
double weights_hidden_output[2];
double bias_hidden[2];
double bias_output;

double tanhActivation(double x)
{
    return std::tanh(x);
}

double tanhDerivative(double x)
{
    return 1.0 - x * x;
}

double sigmoid(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoidDerivative(double x)
{
    return x * (1.0 - x);
}

double randomWeight()
{
    return ((double)rand() / RAND_MAX) * 2 - 1;
}

void initWeight()
{
    for (int i = 0; i < 2; i++)
    {
        for (int j = 0; j < 2; j++)
            weights_input_hidden[i][j] = randomWeight();

        weights_hidden_output[i] = randomWeight();
        bias_hidden[i] = randomWeight();
    }
    bias_output = randomWeight();
}

void forwardPass()
{
    for (int i = 0; i < 2; i++)
    {
        hidden[i] = 0;
        for (int j = 0; j < 2; j++)
            hidden[i] += input[j] * weights_input_hidden[i][j];
        hidden[i] += bias_hidden[i];
        hidden[i] = tanhActivation(hidden[i]);
    }

    output[0] = 0;
    for (int j = 0; j < 2; j++)
        output[0] += hidden[j] * weights_hidden_output[j];
    output[0] += bias_output;
    output[0] = sigmoid(output[0]);
}

void backwardPass(double target, double learningRate)
{
    double error_output = target - output[0];
    double delta_output = error_output * sigmoidDerivative(output[0]);

    double delta_hidden[2];
    for (int j = 0; j < 2; j++)
        delta_hidden[j] = delta_output * weights_hidden_output[j] * tanhDerivative(hidden[j]);

    for (int j = 0; j < 2; j++)
        weights_hidden_output[j] += learningRate * delta_output * hidden[j];

    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            weights_input_hidden[i][j] += learningRate * delta_hidden[j] * input[i];

    bias_output += learningRate * delta_output;
    for (int j = 0; j < 2; j++)
        bias_hidden[j] += learningRate * delta_hidden[j];
}

void trainModel(int epochs, double learningRate)
{
    for (int epoch = 1; epoch <= epochs; epoch++)
    {
        double totalError = 0;
        for (int i = 0; i < trainingInputs.size(); i++)
        {
            input = trainingInputs[i];
            double target = trainingOutputs[i];
            forwardPass();
            backwardPass(target, learningRate);
            totalError += std::pow(target - output[0], 2);
        }

        if (epoch % 1000 == 0)
            std::cout << "Epoch " << epoch << ", Error: " << totalError << std::endl;
    }
}

void testModel()
{
    std::cout << "\nTesting trained network on XOR inputs:\n";

    int accuracy = 0;
    for (int i = 0; i < trainingInputs.size(); i++)
    {
        input = trainingInputs[i];
        forwardPass();
        int predicted = (output[0] >= 0.5) ? 1 : 0;

        std::cout << input[0] << " XOR " << input[1] << " = " << predicted << std::endl;
        if (predicted == trainingOutputs[i])
            accuracy++;
    }
    std::cout << "Accuracy of model:- " << (double)accuracy / trainingOutputs.size() * 100 << '\n';
}

int main()
{
    initWeight();
    trainModel(500, 0.1);
    testModel();
    return 0;
}
