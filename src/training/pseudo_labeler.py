"""伪标签生成器。

使用 DCT 频域特征 + K-Means 聚类自动为无标注样本生成伪标签。
基于聚类中心距离比计算置信度，用于后续迭代精炼。

配置 (来自 unsupervised.yaml pseudo_label):
    clustering:
        method: "kmeans"
        n_clusters: 2
        n_init: 10
    confidence:
        threshold: 0.7
        strategy: "distance_ratio"
"""
from typing import Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class PseudoLabeler:
    """基于聚类的伪标签生成器。

    Args:
        n_clusters: 聚类数 (默认 2: real/fake)
        n_init: K-Means 初始化次数
        confidence_threshold: 置信度阈值，低于此值的样本将被标记为
            低置信度 (label=-1)
        strategy: 置信度计算策略
            - "distance_ratio": 距离比 (到最近中心 / 到次近中心)
            - "distance_margin": 距离差值
        random_state: 随机种子
    """

    def __init__(
        self,
        n_clusters: int = 2,
        n_init: int = 10,
        confidence_threshold: float = 0.7,
        strategy: str = "distance_ratio",
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.confidence_threshold = confidence_threshold
        self.strategy = strategy
        self.random_state = random_state

        self.scaler: Optional[StandardScaler] = None
        self.kmeans: Optional[KMeans] = None
        self.cluster_assignments: Optional[np.ndarray] = None  # 哪个簇被判定为 fake

    def fit(
        self, features: np.ndarray, y_true: Optional[np.ndarray] = None
    ) -> "PseudoLabeler":
        """对特征矩阵执行聚类并确定簇标签映射。

        Args:
            features: (N, D) 特征矩阵 (DCT 高频特征)
            y_true: 可选的真值标签 (仅用于评估阶段做簇映射，
                训练时不应传入)

        Returns:
            self
        """
        # 标准化
        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(features)

        # K-Means 聚类
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )
        clusters = self.kmeans.fit_predict(X)

        # 确定簇标签映射 (哪个簇是 real, 哪个是 fake)
        if y_true is not None:
            # 有真值: 按多数投票映射
            self._map_clusters_by_ground_truth(clusters, y_true)
        else:
            # 无真值 (纯无监督): 假设 DCT 高频能量更高的簇为 fake
            self._map_clusters_by_heuristic(X, clusters)

        return self

    def _map_clusters_by_ground_truth(
        self, clusters: np.ndarray, y_true: np.ndarray
    ) -> None:
        """用真值标签确定每个簇对应的类别。"""
        self.cluster_assignments = {}
        for c in range(self.n_clusters):
            mask = clusters == c
            if mask.sum() == 0:
                continue
            # 多数投票
            fake_ratio = y_true[mask].mean()
            self.cluster_assignments[c] = 1 if fake_ratio >= 0.5 else 0

    def _map_clusters_by_heuristic(self, X: np.ndarray, clusters: np.ndarray) -> None:
        """启发式映射: DCT 高频能量更高的簇 → fake (1)。

        深度伪造视频的 DCT 高频残差通常更强 (生成伪影)。
        """
        self.cluster_assignments = {}
        for c in range(self.n_clusters):
            mask = clusters == c
            if mask.sum() == 0:
                continue
            # 计算该簇的特征平均幅度
            mean_magnitude = np.abs(X[mask]).mean()
            self.cluster_assignments[c] = mean_magnitude

        # 幅度更高的簇 -> fake
        sorted_clusters = sorted(
            self.cluster_assignments.items(), key=lambda x: x[1]
        )
        # 低幅度 = real (0), 高幅度 = fake (1)
        for rank, (c, _) in enumerate(sorted_clusters):
            self.cluster_assignments[c] = rank  # 0 or 1

    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预测伪标签和置信度。

        Args:
            features: (N, D) 特征矩阵

        Returns:
            labels: (N,) 伪标签 (0=real, 1=fake, -1=低置信度)
            confidences: (N,) 置信度 [0, 1]
        """
        if self.kmeans is None:
            raise RuntimeError("必须先调用 fit()")

        X = self.scaler.transform(features)
        distances = self.kmeans.transform(X)  # (N, n_clusters) 到每个中心的距离
        clusters = self.kmeans.predict(X)

        # 映射簇到标签
        labels = np.array([self.cluster_assignments[c] for c in clusters])

        # 置信度计算
        if self.strategy == "distance_ratio":
            confidences = self._confidence_distance_ratio(distances)
        elif self.strategy == "distance_margin":
            confidences = self._confidence_distance_margin(distances)
        else:
            confidences = np.ones(len(features))

        # 低置信度过滤
        labels[confidences < self.confidence_threshold] = -1

        return labels, confidences

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """预测 fake 类别的概率。

        使用到 fake 簇中心距离的 softmax 近似。
        """
        if self.kmeans is None:
            raise RuntimeError("必须先调用 fit()")

        X = self.scaler.transform(features)
        distances = self.kmeans.transform(X)  # (N, 2)

        # 找出 fake 簇的索引
        fake_idx = next(c for c, label in self.cluster_assignments.items() if label == 1)
        real_idx = 1 - fake_idx

        # 距离越近 → 概率越高，用 softmax 近似
        d_fake = distances[:, fake_idx]
        d_real = distances[:, real_idx]

        # P(fake) = exp(-d_fake) / (exp(-d_fake) + exp(-d_real))
        prob_fake = 1.0 / (1.0 + np.exp(d_fake - d_real))
        return prob_fake

    def _confidence_distance_ratio(self, distances: np.ndarray) -> np.ndarray:
        """距离比策略: 到最近中心 / 到次近中心。

        比值越小 → 置信度越高。
        """
        # 按行排序距离
        sorted_dist = np.sort(distances, axis=1)  # (N, 2)
        d1 = sorted_dist[:, 0]  # 最近
        d2 = sorted_dist[:, 1]  # 次近

        # 比值 [0, 1], 越小越好
        ratio = d1 / (d2 + 1e-8)

        # 转为置信度 [0, 1], 比值小 → 置信度高
        confidence = 1.0 - np.clip(ratio, 0.0, 1.0)
        return confidence

    def _confidence_distance_margin(self, distances: np.ndarray) -> np.ndarray:
        """距离差值策略: 次近距离 - 最近距离。

        差值越大 → 置信度越高。
        """
        sorted_dist = np.sort(distances, axis=1)
        d1 = sorted_dist[:, 0]
        d2 = sorted_dist[:, 1]
        margin = d2 - d1

        # 归一化到 [0, 1]
        max_margin = margin.max() if margin.max() > 0 else 1.0
        return np.clip(margin / (max_margin + 1e-8), 0.0, 1.0)

    def get_statistics(self) -> dict:
        """获取聚类统计信息 (拟合后调用)。"""
        if self.kmeans is None:
            return {}

        return {
            "inertia": float(self.kmeans.inertia_),
            "cluster_centers": self.kmeans.cluster_centers_.tolist(),
            "cluster_assignments": {
                str(k): v for k, v in self.cluster_assignments.items()
            },
            "n_iter": int(self.kmeans.n_iter_),
        }


def create_pseudo_labeler(config: dict) -> PseudoLabeler:
    """工厂函数：根据配置创建伪标签生成器。"""
    pl_cfg = config.get("pseudo_label", {})
    cluster_cfg = pl_cfg.get("clustering", {})
    conf_cfg = pl_cfg.get("confidence", {})

    return PseudoLabeler(
        n_clusters=cluster_cfg.get("n_clusters", 2),
        n_init=cluster_cfg.get("n_init", 10),
        confidence_threshold=conf_cfg.get("threshold", 0.7),
        strategy=conf_cfg.get("strategy", "distance_ratio"),
    )
