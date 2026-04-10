import platform
import torch
import os
import copy
import torchao
from torchao.quantization import quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig



class myQuant():
    def __init__(self):
        pass
 
    @staticmethod
    def quantization(model, calibration_loader, device):
        model = copy.deepcopy(model).to("cpu")
        model.eval()

        is_mac = platform.system() == "Darwin"

        if is_mac:
            config = Int8WeightOnlyConfig()
        else:
            config = Int8DynamicActivationInt8WeightConfig()
        quantize_(model, config)

        return model

    @staticmethod
    def saveQuantModel(model, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(model.state_dict(), path)
        print(f"Saved quantized state_dict to: {path}")

    @staticmethod
    def loadQuantModel(path, model_builder):
        # model_builder should return a fresh float model with the same architecture
        with torch.device("meta"):
            model = model_builder().eval()

        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, assign=True)
        model.eval()
        return model

    @staticmethod
    def predictQuantized(model, dataset, labels, printList=True):
        model.eval()

        total = 0
        correct = 0
        isCorrect = [0] * len(labels)
        totalClass = [0] * len(labels)

        with torch.no_grad():
            for inputs, realLabel in dataset:
                inputs = inputs.to("cpu")
                realLabel = realLabel.to("cpu")

                output = model(inputs)
                predicted = torch.argmax(output, dim=1)

                total += realLabel.size(0)
                correct += (predicted == realLabel).sum().item()

                for i in range(realLabel.size(0)):
                    label = realLabel[i].item()
                    totalClass[label] += 1
                    if predicted[i].item() == label:
                        isCorrect[label] += 1

        finalAcc = 100 * correct / total
        if not printList:
            return finalAcc

        print(f"\nTest Accuracy: {finalAcc:.2f}%")
        print(f"Total Correct: {correct}")
        print(f"Total: {total}")
        print("\nPer Class Accuracy:")
        for i in range(len(labels)):
            if totalClass[i] > 0:
                acc = 100 * isCorrect[i] / totalClass[i]
                print(f"{labels[i]}: {acc:.2f}% ({isCorrect[i]}/{totalClass[i]})")
            else:
                print(f"{labels[i]}: No samples")

        return finalAcc