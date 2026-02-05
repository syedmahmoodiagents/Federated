import flwr as fl
import numpy as np

class SimpleClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return [np.array([1.0, 2.0])]

    def fit(self, parameters, config):
        updated = [p + 1 for p in parameters]
        return updated, 10, {}

    def evaluate(self, parameters, config):
        loss = 0.5
        return loss, 10, {}

def main():
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=SimpleClient(),
    )

if __name__ == "__main__":
    main()
