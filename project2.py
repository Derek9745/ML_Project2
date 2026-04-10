import torch
import time
import copy
import random
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, Subset
import os
import matplotlib.pyplot as plt
from dataclasses import dataclass
from PIL import Image


torch.manual_seed(40)

@dataclass
class hyperParams():
    h1 = int = 1024  # Number of neurons in the first hidden layer
    h2 = int = 512  # Number of neurons in the second hidden layer
    n_output = int = 10
    learning_rate = float = 0.001
    epochs = int = 45
    numFilters = int =  32
    numFilter2 = int = 64
    ks = int = 3 #kernal size
    flattened = int = numFilter2 * 7 * 7
    batchSize = int = 512
    decay_rate = float = 0.5
    decay_step = float = 10
    dropRate = float = .5
    labels = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse',  'Ship', 'Truck']
    masterModel = './Master.pth'

def getDevice():
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
    elif torch.mps.is_available(): #For a macos Metal Performace Shader
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f'Using device {device}')
    return device

def getTrainDataSet(batchSize, subsetSize = 50000, train = True, shuffle = True, download = True):
    transformTrain = transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),])

    train_dataset = torchvision.datasets.CIFAR10(root="./data", train=train, download=download, transform=transformTrain)
    subDataSet = Subset(train_dataset, list(range(subsetSize)))
    return DataLoader(subDataSet, batch_size=batchSize, shuffle=shuffle)

def getTestData(batchSize, subsetSize = 10000, train = False, shuffle = False, download = True):
    transformTest = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),])
    test_dataset = torchvision.datasets.CIFAR10(root="./data", train=train, download=download, transform=transformTest)
    subDataSet = Subset(test_dataset, list(range(subsetSize)))
    return DataLoader(subDataSet, batch_size=batchSize, shuffle=shuffle)

def makeGraph(values, xLabel, yLabel, title, filename):
    plt.figure(num=title)
    plt.plot(range(1, len(values) + 1), values)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

class project2Model(nn.Module):
    def __init__(self, h1, h2, output, numFilters, numFilter2, ks, flattened, dropRate):
        super().__init__()
        #CNN 2 layers
        self.cnn = nn.Sequential(nn.Conv2d(3, numFilters,kernel_size=ks, padding= 1),nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2),
                                      nn.Conv2d(numFilters, numFilter2, kernel_size=ks), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))

        #FCN 3 layers
        self.fcn = nn.Sequential(nn.Flatten(), nn.Linear(flattened, h1), nn.ReLU(), nn.Dropout(dropRate),
                                 nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropRate),
                                 nn.Linear(h2, output))

    def forward(self, x):
        x = self.cnn(x)
        x = self.fcn(x)
        return x

def trainModel(model, dataSet, learningRate, epochs, device):
    model.train()
    cel = nn.CrossEntropyLoss()
    adam = torch.optim.Adam(model.parameters(), lr=learningRate)
    costValues = []
    for epoch in range(epochs):
        epoch_loss = 0.0
        for inputs, labels in dataSet:
            inputs, labels = inputs.to(device), labels.to(device)

            adam.zero_grad()
            ouputs = model(inputs)

            loss = cel(ouputs, labels)
            loss.backward()
            adam.step()
            costValues.append(loss.item())
            epoch_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

    return costValues

def predictData(model, dataset, labels, device, printList = True, quant = False):
    if quant:
        device = "cpu"

    # Don't call .to() on quantized models — it breaks QuantizedCPU ops
    if not quant:
        model.to(device)

    model.eval()

    total = 0
    correct = 0
    isCorrect = [0] * len(labels)
    totalClass = [0] * len(labels)
    preds = []
    true = []

    with torch.no_grad():
        for inputs, realLabel in dataset:
            inputs = inputs.to("cpu" if quant else device)
            realLabel = realLabel.to("cpu" if quant else device)

            output = model(inputs)
            prob = torch.softmax(output, dim=1)
            predicted = torch.argmax(prob, dim=1)

            total += realLabel.size(0)
            correct += (predicted == realLabel).sum().item()
            preds.extend(predicted.tolist())
            true.extend(realLabel.tolist())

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
def predictImage(model, dataset=None, labels=None, img=None, transform=None):
    model.eval()
    device = next(model.parameters()).device

    if dataset is None and img is None:
        raise ValueError("Provide either dataset or img_path")

    with torch.no_grad():
        if dataset is not None:
            base_dataset = dataset.dataset if hasattr(dataset, "dataset") else dataset
            index = random.randint(0, len(base_dataset) - 1)
            image, true_label = base_dataset[index]

            image_device = image.unsqueeze(0).to(device)
            logits = model(image_device)
            pred_class = logits.argmax(dim=1).item()

            image_show = image.detach().cpu()

            if len(image_show.shape) == 3 and image_show.shape[0] == 1:
                image_show = image_show.repeat(3, 1, 1)

            if len(image_show.shape) == 3:
                plt.imshow(image_show.permute(1, 2, 0))
            else:
                plt.imshow(image_show)

            if labels is not None:
                plt.title(f"True: {labels[true_label]} | Pred: {labels[pred_class]}")
            else:
                plt.title(f"True: {true_label} | Pred: {pred_class}")

            plt.axis("off")
            plt.show()

        elif img is not None:
            print("Readable:", os.access(img, os.R_OK))
            pil_img = Image.open(img).convert("RGB")

            if transform is None:
                transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

            image_tensor = transform(pil_img).unsqueeze(0).to(device)

            logits = model(image_tensor)
            pred_class = logits.argmax(dim=1).item()

            plt.imshow(pil_img)
            if labels is not None:
                plt.title(f"Pred: {labels[pred_class]}")
            else:
                plt.title(f"Pred: {pred_class}")
            plt.axis("off")
            plt.show()

def saveModel(model, path, acc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'accuracy': acc, 'model_state_dict': model.state_dict()}, path)
    print(f'Saved to: {path}')

def loadModel(path, device):
    hp = hyperParams()
    model = project2Model(hp.h1, hp.h2, hp.n_output, hp.numFilters, hp.numFilter2, hp.ks, hp.flattened, hp.dropRate).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model

def printTime(totalTime):
    print(f"{time.strftime('Time: %H:%M:%S', time.gmtime(totalTime))}")

def userInput():
    device = getDevice()
    hp = hyperParams()
    while True:
        try:
            userI = int(input('Welcome to Project 2. Please Choose one of the following Commands(0 to exit)\n(1.) To Train the model.\n(2.) To load to test the full model.\n(3.) To enter image path to test.\n(4.) To Quantize Model \nEnter Value: '))

            if userI < 0 or userI > 4:
                continue

            if userI == 1:

                print('Loading Training Data')
                trainData = getTrainDataSet(hp.batchSize)

                print('Starting training')
                startTime = time.time()
                workingModel = project2Model(hp.h1, hp.h2, hp.n_output, hp.numFilters, hp.numFilter2, hp.ks, hp.flattened, hp.dropRate).to(device)
                costValue = trainModel(workingModel, trainData, hp.learning_rate, hp.epochs, device)
                
                finishTime = time.time() - startTime
                printTime(finishTime)

                saveModel(workingModel,r"./model.pth",0 )
                
                print('Loading test data')
                testData = getTestData(hp.batchSize)
                
                predictData(workingModel, testData, hp.labels, device)
                predictImage(workingModel,testData, labels= hp.labels)
                makeGraph(costValue, 'Iterations', 'Cost Value', 'Cost over each iteration', "CostOverIteration.png")

            elif userI == 2:

                modelC = input('Please enter a model to test Q. For quantization and M for master: ').lower()
                testData = getTestData(hp.batchSize)
                if modelC == 'm':
                    model = loadModel("./model.pth", device)
                    predictData(model, testData, hp.labels, device)

                elif modelC == 'q':
                    from Quant import myQuant as qt
                    quantDevice = "cpu"
                    quantModel = qt.loadQuantModel(r'./quantModel.pth', lambda: project2Model(hp.h1, hp.h2, hp.n_output,hp.numFilters, hp.numFilter2, hp.ks, hp.flattened, hp.dropRate))
                    print(quantModel)
                    qt.predictQuantized(quantModel, testData, hp.labels)

                else:
                  print('Invalid input bringing you our to main menu')

            elif userI == 3:
                model = loadModel('./model.pth', device)
                while True:
                    userPath = input('Please Enter Image Path:')
                    if os.path.exists(userPath):
                        #load model
                        
                        predictImage(model, labels= hp.labels, img= userPath)
                        break
                    else:
                        print('Path does not exist!\nEnter Valid Path: ')

            elif userI == 4:
                from Quant import myQuant as qt
                from Pruning import myPrune as prng
                trainData = getTrainDataSet(hp.batchSize, 10000)
                model = loadModel('./model.pth', device)


                #pruning
                prng.pruning(model, 0.3)  
                prng.tuning_after_pruning(model, trainData, device, epochs=5)
                prng.make_pruning_permanent(model)
                saveModel(model, './pruned_model.pth', 0)




                quatModel = qt.quantization(model, trainData, device )
                qt.saveQuantModel(quatModel, './quantModel.pth')
                testData = getTestData(hp.batchSize)
                qt.predictQuantized(quatModel, testData,hp.labels)

            elif userI == 0:
                exit()

        except (ValueError, TypeError) as e:
            print(f'error: {e}\nPlease enter a valid number')


def main():
    userInput()

if __name__ == "__main__":
    main()
