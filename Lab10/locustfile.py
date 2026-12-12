import numpy as np
from locust import HttpUser, task, between


IMAGE = np.zeros((28, 28), dtype=np.float32).tolist()


class FashionMnistUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict(self) -> None:
        self.client.post("/predict", json={"image": IMAGE}, name="/predict")
