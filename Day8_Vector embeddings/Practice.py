import faiss
from sentence_transformers import SentenceTransformer
grocery_items = [
    "Fresh red apples from Washington state",
    "Organic bananas, ripe and sweet",
    "Whole wheat bread loaf",
    "Low-fat milk, 1 gallon",
    "Free-range chicken eggs, dozen",
    "Cheddar cheese block",
    "Brown rice, 2 lb bag",
    "Extra virgin olive oil, 500ml",
    "Fresh spinach leaves, 1 bag",
    "Almond butter, creamy texture"
]
model=SentenceTransformer("all-MiniLM-L6-v2")
embeddings=model.encode(grocery_items).astype('float32')
dimensions=embeddings.shape[1]
index=faiss.IndexFlatL2(dimensions)
index.add(embeddings)

faiss.write_index(index,"fiass_grocery.index")
print("Index created as faiss grocery")
loaded_index=faiss.read_index("fiass_grocery.index")
print("Index loaded")
query="I want healthy leaf vegetable"
query_vector = model.encode([query]).astype('float32')
k=5
distance,indices=loaded_index.search(query_vector,k)
for i,idx in enumerate(indices[0]):
    print(f"{i+1}.{grocery_items[idx]} (Distance:{distance[0][i]:.4f})")