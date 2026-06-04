# procesar_para_exportar.py

import os
import shutil
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from tqdm import tqdm

def main():
    print("PROCESANDO CONTEXTO PARA RAG")
    print("=" * 50)

    # Configuración
    TXT_PATH = "contexto.txt"
    DB_PATH = "chroma_db_rag"

    # 1. Leer texto
    print("📖 Leyendo archivo de texto...")

    with open(TXT_PATH, "r", encoding="utf-8") as f:
        texto = f.read()

    print(f"   {len(texto):,} caracteres")

    # 2. Chunking
    print(" Creando chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(texto)

    print(f"   {len(chunks)} chunks")

    # 3. Embeddings con GPU
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    embeddings_model = HuggingFaceEmbeddings(
    	model_name="sentence-transformers/all-MiniLM-L6-v2",
    	model_kwargs={'device': device}
     )

    print(f"Usando dispositivo: {device}") 

    # 4. Crear ChromaDB
    print(" Guardando en ChromaDB...")

    client = chromadb.PersistentClient(path=DB_PATH)

    try:
        client.delete_collection("rag")
    except:
        pass

    collection = client.create_collection("rag")

    # Procesar en batches
    batch_size = 64

    for i in tqdm(range(0, len(chunks), batch_size)):

        batch_chunks = chunks[i:i + batch_size]

        batch_embeddings = []

        for chunk in batch_chunks:
            emb = embeddings_model.embed_query(chunk)
            batch_embeddings.append(emb)

        for j, chunk in enumerate(batch_chunks):

            collection.add(
                ids=[f"chunk_{i+j}"],
                documents=[chunk],
                embeddings=[batch_embeddings[j]]
            )

    print("\n PROCESAMIENTO COMPLETADO")
    print(f" Base de datos: {DB_PATH}")

    # 5. Comprimir para transferir
    print("\n Comprimiendo para transferir...")

    shutil.make_archive("chroma_db_rag", 'zip', DB_PATH)

    print(" Archivo creado: chroma_db_rag.zip")

    # Mostrar tamaño
    size_mb = os.path.getsize("chroma_db_rag.zip") / (1024 * 1024)

    print(f" Tamaño: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
