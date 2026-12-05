'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import math

from local_code.base_class.method import method
from torch import nn
from torch.nn.parameter import Parameter
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np


class Method_GCN_Citeseer(method, nn.Module):
    class GraphConvolution(nn.Module):
        def __init__(self, in_features, out_features, bias=True):
            super(Method_GCN_Citeseer.GraphConvolution, self).__init__()

            self.in_features = in_features
            self.out_features = out_features

            self.weight = Parameter(
                torch.FloatTensor(in_features, out_features)
            )

            if bias:
                self.bias = Parameter(torch.FloatTensor(out_features))
            else:
                self.register_parameter('bias', None)
            self.reset_parameters()

        def reset_parameters(self):
            stdv = 1. / math.sqrt(self.weight.size(1))

            self.weight.data.uniform_(-stdv, stdv)

            if self.bias is not None:
                self.bias.data.uniform_(-stdv, stdv)


        def forward(self, x, adj):
            support = torch.mm(x, self.weight)
            output = torch.sparse.mm(adj, support)

            if self.bias is not None:
                return output + self.bias
            else:
                return output

    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)

        self.max_epoch = 20
        self.learning_rate = 0.01
        self.weight_decay = 20e-4

        self.hidden_size = 32
        self.dropout = 0.5

        self.loss_history = []
        self.accuracy_history = []
        self.test_loss_history = []
        self.test_accuracy_history = []

        self.gc1 = self.GraphConvolution(3703, self.hidden_size)
        self.gc2 = self.GraphConvolution(self.hidden_size, self.hidden_size)
        self.gc3 = self.GraphConvolution(self.hidden_size, self.hidden_size)
        self.gc4 = self.GraphConvolution(self.hidden_size, 6)


        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x, adj):
        # First graph convolution
        x = F.relu(self.gc1(x, adj))
        # Dropout
        x = F.dropout(
            x,
            self.dropout,
            training = self.training
        )
        x = F.relu(self.gc2(x, adj))
        x = F.dropout(
            x,
            self.dropout,
            training=self.training
        )
        x = F.relu(self.gc3(x, adj))
        x = F.dropout(
            x,
            self.dropout,
            training=self.training
        )
        # fourth graph convolution
        x = self.gc4(x, adj)
        return x

    def train_model(self, data):

        graph = data["graph"]
        train_test_val = data["train_test_val"]

        x = graph["X"]
        y = graph["y"]
        adj = graph["utility"]["A"]

        idx_train = train_test_val["idx_train"]
        idx_test = train_test_val["idx_test"]

        # Store graph information for testing
        self.x = x
        self.y = y
        self.adj = adj


        optimizer = optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        #training loop for each epoch
        for epoch in range(self.max_epoch):
            self.train()

            optimizer.zero_grad()

            # Forward pass using the entire graph
            outputs = self.forward(x, adj)

            # Calculate loss using training nodes only
            loss = self.criterion(outputs[idx_train], y[idx_train])

            # Backpropagation
            loss.backward()
            optimizer.step()

            _, train_loss, train_accuracy = self.test(idx_train)
            _, test_loss, test_accuracy = self.test(idx_test)

            self.loss_history.append(train_loss)
            self.test_loss_history.append(test_loss)

            self.accuracy_history.append(train_accuracy)
            self.test_accuracy_history.append(test_accuracy)



            print(
                f"Epoch {epoch + 1}/{self.max_epoch} "
                f"Loss: {train_loss:.4f} "
                f"Accuracy: {train_accuracy:.4f}"
            )

    def test(self, idx):
        self.eval()
        correct = 0
        total = 0
        test_loss = 0.0

        predictions = []

        with torch.no_grad():

            # Forward pass using the entire graph
            outputs = self.forward(self.x, self.adj)

            # Select the requested nodes
            outputs = outputs[idx]
            labels = self.y[idx]

            # Calculate predictions
            predicted = outputs.argmax(dim=1)
            predictions.extend(predicted.cpu().numpy())

            total = labels.size(0)


            # Calculate loss
            test_loss = self.criterion(outputs, labels).item()

            correct = (predicted == labels).sum().item()


        epoch_loss = test_loss
        epoch_test_accuracy = correct / total

        return predictions, epoch_loss, epoch_test_accuracy

    def run(self):
        print("Starting training...")

        self.train_model(
            self.data
        )

        # Retrieve training and testing indices
        train_test_val = self.data["train_test_val"]

        idx_train = train_test_val["idx_train"]
        idx_test = train_test_val["idx_test"]

        train_predictions, _, _ = self.test(idx_train)

        print("Start testing...")

        predictions, _, _ = self.test(idx_test)


        return {
            "train_pred_y": train_predictions,
            "train_true_y": self.data["graph"]["y"][idx_train].cpu().numpy(),
            "pred_y": predictions,
            "true_y": self.data["graph"]["y"][idx_test].cpu().numpy()
        }