from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

iris=load_iris()
X=iris.data
y=iris.target

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)

neighbors=NearestNeighbors(n_neighbors=5)
neighbors.fit(X_scaled)
distances,indices=neighbors.kneighbors(X_scaled)
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X_scaled)

k_distances=np.sort(distances[:,4])
plt.figure(figsize=(10,6))
plt.plot(k_distances)
plt.xlabel("Data Points")
plt.ylabel("Distance of the 5th Nearest neighbor")
plt.title("K-Distance graph")
plt.show()
final_result=[]
eps_val=[0.4,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1,1.25]
results=[]
for val in eps_val:
    model=DBSCAN(
    eps=val,
    min_samples=5
    )
    labels=model.fit_predict(X_scaled)
    score=silhouette_score(X_scaled[labels != -1],labels[labels != -1])
    n_clusters=len(set(labels))-(1 if -1 in labels else 0)
    n_noise=np.sum(labels==-1)
    results.append({
        "eps": val,
        "Silhouette Score": score,
        "Number of Clusters": n_clusters,
        "Number of Noise": n_noise
    })
   
df_dbscan=pd.DataFrame(results)
# df_dbscan_sorted=df_dbscan.sort_values(by="Silhouette Score",ascending=False)
print(df_dbscan)
filtered=df_dbscan[df_dbscan["Number of Noise"] <= 10]
best_row=filtered.loc[filtered["Silhouette Score"].idxmax()]
best_eps=best_row["eps"]
print(best_eps)

best_model_dbscan=DBSCAN(
    eps=best_eps,
    min_samples=5
)
labels_dbscan=best_model_dbscan.fit_predict(X_scaled)
best_model_dbscan_score=silhouette_score(X_scaled[labels_dbscan != -1],labels_dbscan[labels_dbscan != -1])

final_result.append({
    "Model":"DBSCAN",
    "eps": best_eps,
    "Silhouette Score": best_model_dbscan_score
    })

print(labels_dbscan)
plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=labels,
    cmap="viridis"
)
plt.title("Scatter plot after PCA with DBSCAN as model")
plt.show()

results_knn=[]
for k in range(2,11):
    model = KMeans(
        n_clusters=k,
        random_state=42
    )
    labels_knn=model.fit_predict(X_scaled)
    inertia=model.inertia_
    score_knn=silhouette_score(X_scaled,labels_knn)

    results_knn.append({
        "K":k,
        "Inertia": inertia,
        "Silhouette Score": score_knn
    })
df_knn=pd.DataFrame(results_knn)
df_knn_sorted=df_knn.sort_values(by="Silhouette Score",ascending=False)
print(df_knn_sorted)
best_k=int(df_knn_sorted.iloc[0]["K"])
print(best_k)

best_model_knn=KMeans(
    n_clusters=best_k,
    random_state=42
)
best_model_knn.fit(X_scaled)
labels_knn= best_model_knn.labels_
print(labels_knn)
best_model_knn_score=silhouette_score(X_scaled,labels_knn)
best_model_knn_inertia=best_model_knn.inertia_

final_result.append({
    "Model":"K-Means",
    "Inertia": best_model_knn_inertia,
    "Silhouette Score": best_model_knn_score
})

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=labels_knn,
    cmap="viridis"
)
plt.title("Scatter plot after PCA with K-Means as model")
plt.show()
final_df=pd.DataFrame(final_result)
print(final_df)




