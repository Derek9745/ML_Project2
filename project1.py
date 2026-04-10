import torch
import time
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import random
from Activation import ActivationLayer as act
from regandnorm import RegAndNorm as reg
import os
import matplotlib.pyplot as plt

#define device
if torch.cuda.is_available():
    device = torch.device('cuda:0')
elif torch.mps.is_available(): #For a macos Metal Performace Shader
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f'Using device {device}')

#set hyperParameters
torch.manual_seed(40)
n_h1 = 1024  # Number of neurons in the first hidden layer
n_h2 = 512  # Number of neurons in the second hidden layer
n_output = 10  
learning_rate = 0.001
epochs = 45
numFilters = 32
numFilter2 = 64
ks = 3 #kernal size
flattened = numFilter2 * 7 * 7
batchSize = 512
decay_rate = 0.5
decay_step = 10

#labelsx
labels = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse',  'Ship', 'Truck']

#images
transformTrain = transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomCrop(32, padding=4),
transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
transformTest = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
# Load CIFAR-10 datasets
train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transformTrain)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transformTest)

train_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batchSize, shuffle=False)
print(f'Training Images: {len(train_dataset)}\nTest Images: {len(test_dataset)}')

def makeGraph(values, xLabel, yLabel, Title, filename):
    plt.figure(num=Title) 
    plt.plot(range(1, len(values) +1 ), values)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    plt.text(len(values), values[-1], str(values[-1]))
    plt.title(Title)
    plt.tight_layout()
    plt.savefig(filename)
    #plt.show()

def savLoad(path):
    if os.path.exists(path):
        return 'Success!'
    else:
        return 'Failure'
    
def getPrevAcc(path):
    if not os.path.exists(path):
        return -1.00
    model = torch.load(path, map_location=device)
    acc = model["accuracy"]
    return acc

def loadNow():
    modelName = 'Proj1'
    folder = 'Model'

def saveModel(params, filePath = r'Model/Proj1Model.pth', accuracy = 0.0):
    Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3 = params
    oldAcc = getPrevAcc(filePath)
    if oldAcc >= accuracy:
        print("previous model had a better accuracy. Not saving")
        return
    
    projModel = {'accuracy':accuracy, 'Wc1': Wc1.detach().cpu(), 'bc1': bc1.detach().cpu(), 'Wc2': Wc2.detach().cpu(), 'bc2': bc2.detach().cpu(), 
                'W1': W1.detach().cpu(), 'b1': b1.detach().cpu(), 'W2': W2.detach().cpu(), 'b2': b2.detach().cpu(), 
                'W3': W3.detach().cpu(), 'b3': b3.detach().cpu()}
    
    torch.save(projModel, filePath)
    print(f'Saving was a {savLoad(filePath)}')

def loadModel(path = 'Model/Proj1Model.pth'):
    model = torch.load(path, map_location=device)
    print(f'Loading was a {savLoad(path)}')

    Wc1 = torch.nn.Parameter(model['Wc1'].to(device))
    bc1 = torch.nn.Parameter(model['bc1'].to(device))

    Wc2 = torch.nn.Parameter(model['Wc2'].to(device))
    bc2 = torch.nn.Parameter(model['bc2'].to(device))

    W1 = torch.nn.Parameter(model['W1'].to(device)) 
    b1 = torch.nn.Parameter(model['b1'].to(device)) 
  
    W2 = torch.nn.Parameter(model['W2'].to(device)) 
    b2 = torch.nn.Parameter(model['b2'].to(device))
  
    W3 = torch.nn.Parameter(model['W3'].to(device)) 
    b3 = torch.nn.Parameter(model['b3'].to(device)) 

    params = (Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3)
    return params

def cnnPath(inputs, Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3, training = False):
    #conv 1
    C1 = reg.con2d(inputs, Wc1, bc1, padding= 1)
    #C1 = torch.nn.functional.conv2d(inputs, Wc1, bc1, padding=1) 
    A0 = act.relu(C1)
    P1 = torch.nn.functional.max_pool2d(A0, kernel_size=2, stride=2)

    #C2 = torch.nn.functional.conv2d(P1, Wc2, bc2) 
    C2 = reg.con2d(P1, Wc2, bc2)
    A1 = act.relu(C2)
    P2 = torch.nn.functional.max_pool2d(A1, kernel_size=2, stride=2)

    #New Shape of X
    X= P2.reshape(P2.size(0), -1).T

    return forwardPath(X, W1, b1, W2, b2, W3, b3, training)

def forwardPath(X, W1, b1, W2, b2, W3, b3, training = False):
    #Fcl1
    Z1 = torch.mm(W1, X) + b1  # First hidden layer pre-activation, use torch.mm()
    #A1 = torch.sigmoid(Z1) # First hidden layer activation, use torch.sigmoid()
    A1 = act.relu(Z1)
    #A1 = act.tanH(Z1)
    if training:
        A1 = reg.dropout(A1, .5)
    Z2 = torch.mm(W2, A1) + b2  # Second hidden layer pre-activation, use torch.mm()

    #Fcl2
    #A2 = torch.sigmoid(Z2)  # Second hidden layer activation, use torch.sigmoid()
    A2 = act.relu(Z2)
    #A2 = act.tanH(Z2)
    if training:
        A2 = reg.dropout(A2, .5)

    #Fcl3
    Z3 = torch.mm(W3, A2) + b3 # Output layer pre-activation (logits), use torch.mm()     
    A3 = act.softmax(Z3)

    return A3

def pytorch_3_layer_network(train_loader,  n_h1, n_h2, n_output, learning_rate, epochs, decay_rate=1.0,decay_step=1000):
    rate = 0.01
    Wc1 = torch.nn.Parameter(torch.randn(numFilters, 3, ks, ks, device=device) *rate)
    bc1 = torch.nn.Parameter(torch.zeros(numFilters, device=device))

    Wc2 = torch.nn.Parameter(torch.randn(numFilter2, numFilters, ks, ks, device=device) * rate)
    bc2 = torch.nn.Parameter(torch.zeros(numFilter2, device=device))

    W1 = torch.nn.Parameter(torch.randn(n_h1, flattened, device=device) *rate) 
    b1 = torch.nn.Parameter(torch.zeros((n_h1, 1), device=device)) 
  
    W2 = torch.nn.Parameter(torch.randn(n_h2, n_h1, device=device) *rate) 
    b2 = torch.nn.Parameter(torch.zeros((n_h2,1), device=device))
  
    W3 = torch.nn.Parameter(torch.randn(n_output, n_h2, device=device) * rate) 
    b3 = torch.nn.Parameter(torch.zeros((n_output, 1), device=device)) 

    cost_values = []
    params = (Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3)
    m = {}
    velo = {}
    t = [0]
    trainAcc = []
    testAcc = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        #cosine decay algo for ablation testing
        #learning_rate = reg.cosineDecay(initial_lr,minLr=1e-5,epoch = epoch,totEpoch = epochs)

        #step decay algo for ablation testing
        """if epoch % decay_step == 0 and epoch > 0:
            learning_rate *= decay_rate
            print(f"Updated Learning Rate: {learning_rate:.6f}")"""
        for data in train_loader:
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.to(device)
            #X = inputs.view(-1, n_x).T
            #y = labels
            y = torch.nn.functional.one_hot(labels, num_classes=n_output).T.float()

            #A3 = forwardPath(X, W1, b1, W2, b2, W3, b3, True)
            A3 = cnnPath(inputs, Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3, True)
            
            J = act.cross_entropy_loss(A3, y, len(inputs))
            #J = reg.l1Reg(J, 0.001, (W1, W2, W3) )
            J.backward()

            #regulazation 
            reg.ADAM(params, learning_rate, m, velo, t)
            #reg.SGD(params, learning_rate)
            #reg.momentum(params, learning_rate, velo, 0.8)
            reg.zeroGrad(params)

            cost_values.append(J.item())
            epoch_loss += J.item()

        tempTestAcc = predictData(test_loader, params, labels, False)
        tempTrainAcc = predictData(train_loader, params, labels, False)

        trainAcc.append(tempTrainAcc)
        testAcc.append(tempTestAcc)

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f},LR:{learning_rate:.6f}")

    return cost_values, params, trainAcc, testAcc

def predictImage(dataset, index, params, labels):
    Wc1, bc1, Wc2, bc2,W1, b1, W2, b2, W3, b3 = params

    image, trueLabel = dataset[index]
    image = image.to(device)

    with torch.no_grad():
        #X = image.view(1, -1).T
        #A3 = forwardPath(X, W1, b1, W2, b2, W3, b3)
        #predClass = torch.argmax(A3, dim=0).item()
        imageBatch = image.unsqueeze(0)
        A3 = cnnPath(imageBatch, Wc1,bc1,Wc2, bc2, W1, b1, W2, b2, W3, b3)
        predClass = torch.argmax(A3, dim=0).item()

    print(f'Actual label: {labels[trueLabel]}')
    print(f'Label guess: {labels[predClass]}')

    img = image.detach().cpu() * 0.5 + 0.5
    img = img.permute(1, 2, 0)

    plt.imshow(img)
    plt.title(f'True {labels[trueLabel]} | Pred: {labels[predClass]}')
    plt.axis('off')
    plt.show()

def predictData(dataset, params, labels, printList = True):
    Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3 = params

    total = 0
    correct = 0

    isCorrect = [0] * len(labels)
    totalClass = [0] * len(labels)

    preds = []
    true = []

    with torch.no_grad():
        for inputs, realLabel in dataset:
            inputs = inputs.to(device)
            realLabel = realLabel.to(device)
            #X = inputs.view(inputs.size(0), -1).T
            #A3 = forwardPath(X, W1, b1, W2, b2, W3, b3)
            A3 = cnnPath(inputs, Wc1, bc1, Wc2, bc2, W1, b1, W2, b2, W3, b3)
            
            predicted = torch.argmax(A3, dim=0)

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

def main():
    #check and create if model folder exists
    os.makedirs('Model', exist_ok=True)
### Timing and execution ###
    start_time = time.time()
    cost_values, params, train, test = pytorch_3_layer_network(train_loader, n_h1, n_h2, n_output, learning_rate, epochs)
    total_time = time.time() - start_time
    accuracy = predictData(test_loader, params, labels)

    saveModel(params, accuracy= accuracy)
    # Predict one image from test set
    predictImage(test_dataset, random.randrange(len(test_dataset)), params, labels)
    # Plotting the cost value over iterations
    makeGraph(cost_values, 'Iterations', 'Cost Value', 'Cost over each iteration', "CostOverIteration.png")
    makeGraph(train, 'Epoch', 'Accuracy %', 'Training accuracy over each epoch', "TrainingAcc.png")
    makeGraph(test,'Epoch', 'Accuracy %', 'Test accuracy over each epoch', "TestAcc.png")
    plt.show()
    
    print(f"{time.strftime('Time: %H:%M:%S', time.gmtime(total_time))}")
    print(f"Final cost value: {cost_values[-1]:.6f}")

if __name__ == "__main__":
    main()
