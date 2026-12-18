from sklearn.cluster import KMeans

from config import RANDOM_STATE


class KMeansModel:
    def __init__(self, n_clusters=2):
        self.model = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)

    def fit(self, X):
        return self.model.fit_predict(X)
