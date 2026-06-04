import chromadb
from sentence_transformers import SentenceTransformer
import subprocess
import os
import zipfile

print("="*50)
print("RAG")
print("="*50)

# 1. Verificar ChromaDB
print("\n1. Cargando ChromaDB...")

if not os.path.exists("./chroma_db_rag"):

    print("ERROR: No encuentro chroma_db_rag/")

    if os.path.exists("chroma_db_rag.zip"):

        print("   Descomprimiendo chroma_db_rag.zip...")

        with zipfile.ZipFile("chroma_db_rag.zip", 'r') as zip_ref:
            zip_ref.extractall(".")

        print("Descomprimido")

    else:
        exit(1)

client = chromadb.PersistentClient(path="./chroma_db_rag")

collection = client.get_collection("rag")

print(f"  {collection.count()} chunks cargados")

# 2. Cargar embeddings
print("\n2. Cargando modelo de embeddings...")

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

print("   Modelo listo")

# 3. Pregunta del usuario
pregunta = input("\n¿Qué quieres preguntar?\n> ")

# 4. Buscar contexto
print("\n Buscando contexto...")

query_emb = model.encode(pregunta).tolist()

resultados = collection.query(
    query_embeddings=[query_emb],
    n_results=3
)

# 5. Mostrar fuentes encontradas
print(f"\n Encontrados {len(resultados['documents'][0])} fragmentos:")

for i, doc in enumerate(resultados['documents'][0]):

    print(f"\n   Fragmento {i+1} (relevancia: {1 - resultados['distances'][0][i]:.2f}):")

    print(f"   {doc[:300]}...")

# 6. Generar respuesta con Ollama
print("\nGenerando respuesta con Ollama...")

contexto = "\n\n---\n\n".join(resultados['documents'][0])

prompt = f"""Responde usando SOLO el siguiente contexto.

CONTEXTO:
{contexto}

PREGUNTA:
{pregunta}

RESPUESTA (en español, clara y concisa):"""

# Llamar a Ollama
result = subprocess.run(
    ['ollama', 'run', 'llama3.2:3b', prompt],
    capture_output=True,
    encoding='utf-8'
)

print("\n" + "="*50)
print("RESPUESTA:")
print("="*50)

print(result.stdout)

print("="*50)