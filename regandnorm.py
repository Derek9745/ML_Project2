import torch
import math
class RegAndNorm:
    def __init__(self):
        pass

    @staticmethod
    def l1Reg(loss, lam, weights):
        #tot = L + Lamda * Sum|w_i|
        pent = 0.0
        for w in weights:
            pent += torch.sum(torch.abs(w))
        return loss + lam * pent

    @staticmethod
    def l2Reg(loss, lam, weights):
        #tot = L + Lamda * Sum w_i ^2
        pent = 0.0
        for w in weights:
            pent += torch.sum(w ** 2)
        return loss + lam * pent

    @staticmethod
    def dropout(A, prob):
        #https://docs.pytorch.org/docs/stable/generated/torch.rand_like.html
        if prob == 1.0:
            print('cannot proceed with drop out. Marked to keep all nodes')
            return A
        drop = (torch.rand_like(A) < prob).float()
        return (A * drop)      

    @staticmethod
    def SGD(params, learnRate):
        # w = w - n * ( gL / gW) g = gradient 
        with torch.no_grad():
            for i in params:
                if i.grad is not None:

                    i-= learnRate * i.grad

    @staticmethod
    def momentum(params, learningRate, velo, beta):
        #https://cs231n.github.io/neural-networks-3/#sgd not code it's a text book. 
        with torch.no_grad():
            for i in range(len(params)): 
                p = params[i]
            
                velo[i] = beta * velo[i] - learningRate * p.grad
                p += velo[i]
    
    @staticmethod
    def zeroGrad(params):
        for p in params:
            if p.grad is not None:
                p.grad.zero_()

    @staticmethod
    def ADAM(params, learningRate, m, v, t):
        # https://cs231n.github.io/neural-networks-3/#sgd
        beta = 0.9
        beta2=0.999
        epilson = 1e-8
        t[0] += 1

        with torch.no_grad():
            for i in range(len(params)):
                p = params[i]
                if i not in m:

                    m[i] = torch.zeros_like(p)
                    v[i] = torch.zeros_like(p)

                g = p.grad

                m[i] = beta * m[i] + (1 - beta) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g ** 2)

                mHat = m[i] / (1 - beta ** t[0])
                vHat = v[i] / (1 - beta2 ** t[0])

                p -= learningRate * mHat / (torch.sqrt(vHat) + epilson)

        return t

    @staticmethod
    def  cosineDecay(initialLR, minLr, epoch, totEpoch):
        #lr = minLr = .5 * (initial - minLr) * (1 + cos((epoch /Total epoch) * pi))
        return minLr + .5 * (initialLR - minLr) * (1 + math.cos(math.pi * epoch / totEpoch))
    
    @staticmethod
    def expDecay(leaningRate, epoch, decayRate = .95):
        #learn Rate * (decay ^ epoch)
        return leaningRate * (decayRate ** epoch)

    @staticmethod
    def con2d(inputs, filters, bias, padding = 0, stride=1):
        #https://docs.pytorch.org/docs/stable/generated/torch.nn.Unfold.html
        #https://medium.com/%40blackhole.large/pytorch-advanced-tutorial-vectorization-convolution-and-data-handling-0e55c24f08dc#convolution-like-operations
        #https://medium.com/latinxinai/vectorized-convolution-operation-using-numpy-b122fd52fba3
        bSize, inC, inH, inW = inputs.shape
        outC,c, kh, kw = filters.shape

    
        miniMat = torch.nn.functional.unfold(inputs, kernel_size=(kh, kw), padding=padding, stride=stride)

        filtersFlat = filters.view(outC, -1)
        output= filtersFlat @ miniMat
        
        output = output + bias.view(1, outC, 1)

        outH = (inH + 2 * padding - kh) // stride + 1
        outW = (inW + 2 * padding - kw) // stride + 1

        output = output.view(bSize, outC, outH, outW)

        return output
