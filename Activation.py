import torch
class ActivationLayer:
    def __init__(self):
        pass

    @staticmethod
    def relu(z):
        #https://docs.pytorch.org/docs/stable/generated/torch.maximum.html 
        return torch.maximum(torch.tensor(0.0, device=z.device, dtype=z.dtype), z)

    @staticmethod
    def leakyRelu(z):
        #https://docs.pytorch.org/docs/stable/generated/torch.where.html
        # x if x > 0 and axx x <=0
        return torch.where(z > 0, z, 0.01 * z)

    @staticmethod
    def tanH(z):
        #return np.tanh(z)
        return (torch.exp(z) - torch.exp(-z)) / (torch.exp(z) + torch.exp(-z))

    @staticmethod
    def cross_entropy_loss(A, y, m):
      temp = torch.clamp(A, min=1e-10)  # prevents log 0, started to occur. 
      return (-torch.sum(y * torch.log(temp))) / m

    @staticmethod
    def sigmoid(Z):
        return 1 / (1 + torch.exp(-Z))

    @staticmethod
    def sigmoid_derivative(A):
        return A * (1 - A)

    @staticmethod
    def softmax(Z):
        temp = Z - Z.max(dim=0, keepdim=True).values # to keep it stable. happened intrainign had to fix. getting NAN
        Simplex = torch.exp(temp)
        return  Simplex/ Simplex.sum(dim=0, keepdim=True)
