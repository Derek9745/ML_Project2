# CSI4140Project1
A deep neural network (DNN) using PyTorch to classify images from the CIFAR-10 dataset.
With limited use for pytorch, I manually implemented the required layers and algorithms without using PyTorch's built-in functions

The Model Achieves around an 80% test accuracy.

Train images: 50 k
Test images: 10 k
Classes(output) = 10 labels = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse',  'Ship', 'Truck']

Model Architecture:
AF = Activation Function
Convolutional Layer
C1 =Conv2D(32 filters, 3x3) to AF(ReLU) to Maxpool
C2= Conv2D(64 filters, 3x3) to AF(ReLU) to Maxpool

Fully Connected Netwrok:
A1 =Flatten to 1024 Neurons to dropout to AF(RelU)
A2 = 512 Neurons to dropout to AF(ReLU)
A3 = 10 ouputs to AF(softmax)

Regularization 
Dropout = p =.5
Random Flip, RandomCrop, ColorJitter.

Training:
Loss Function: Cross Entropy
Optimizer: Adam
Learning Rate: .0001
Epochs 40-50

How To Run:
pip install pytorch, torchvision matplotlib
run training: start script

Structure:
|-main.py
|-Activation.py
|-reandnorm.py
|-model/
|-readme

Authors:
Michael Wilson
Derek Hehn
