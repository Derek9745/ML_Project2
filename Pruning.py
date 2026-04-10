
import torch.nn.utils.prune as prune
import platform
import torch
import os
import copy
import torch.nn as nn


class myPrune():
    def __init__(self):
        pass
     
    @staticmethod
    def pruning(model,amount = 0.3):
        parameters_to_prune = [(model.cnn[0],'weight'),  # first Conv2d
                            (model.cnn[3],'weight'), # second Conv2d
                            (model.fcn[1],'weight'),  # first Linear
                            (model.fcn[4],'weight'), # second Linear
                            (model.fcn[7],'weight')] # third Linear
        

        #prunes 30 percent from total model, but only prunes by importance per layer i.e. maybe 10% one layer, 50% another layer,etc
        prune.global_unstructured(parameters_to_prune, 
                                pruning_method=prune.L1Unstructured,
                                amount=amount)
        
        #we can also add different amounts of pruning depending on the type of layer, if we want?

        
        print(f"Globally pruned {amount*100:.1f}% of weights.")

        return model
    
    @staticmethod
    def tuning_after_pruning(model, trainData, device, epochs=5, lr=1e-4):
        print("Starting fine-tuning after pruning...")

        model.train()
        model.to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        for epoch in range(epochs):
            epoch_loss = 0.0

            for inputs, labels in trainData:
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            print(f"[Fine-tune] Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

        print("Finished fine-tuning.")
        return model 

    #tuning for after static pruning
    @staticmethod
    def make_pruning_permanent(model):
        for module, i in [
            (model.cnn[0], 'weight'),
            (model.cnn[3], 'weight'),
            (model.fcn[1], 'weight'),
            (model.fcn[4], 'weight'),
            (model.fcn[7], 'weight')
        ]:
            prune.remove(module, 'weight')

        print("Pruning made permanent.")
