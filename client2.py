import flwr as fl
import numpy as np


class SimpleClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        print("get_parameters called")
        return [np.array([1.0, 2.0])]

    def fit(self, parameters, config):
        print("fit called with parameters:", parameters)
        updated = [p + 1 for p in parameters]
        print("sending updated parameters:", updated)
        return updated, 10, {}

    def evaluate(self, parameters, config):
        print("evaluate called")
        return 0.5, 10, {}

def main():
    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=SimpleClient(),
    )

if __name__ == "__main__":
    main()

