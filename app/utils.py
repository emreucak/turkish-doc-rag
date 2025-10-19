# # app/utils.py

# import os
# import faiss
# import pickle
# from langchain_community.vectorstores import FAISS

# def load_faiss_index(folder_path="vectorstore"):
#     """
#     Kayıtlı FAISS index ve metadataları yükler.
#     """
#     index_path = os.path.join(folder_path, "index.index")
#     store_path = os.path.join(folder_path, "index.pkl")

#     if not os.path.exists(index_path) or not os.path.exists(store_path):
#         raise FileNotFoundError("FAISS index veya metadata dosyası bulunamadı.")

#     index = faiss.read_index(index_path)
#     with open(store_path, "rb") as f:
#         vectorstore = pickle.load(f)

#     vectorstore.index = index
#     return vectorstore

import os
import pickle
import faiss

def load_faiss_index(index_path: str):
    # index_path: örnek: "vector_store/index.index"
    index_dir = os.path.dirname(index_path)
    metadata_path = os.path.join(index_dir, "index_metadata.pkl")

    print(f"🔍 FAISS Index yolu: {index_path}")
    print(f"🔍 Metadata yolu: {metadata_path}")

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        raise FileNotFoundError("FAISS index veya metadata dosyası bulunamadı.")

    index = faiss.read_index(index_path)

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    return metadata, index, None  # Gerekirse 3. parametre olarak embedding objesi eklenebilir

