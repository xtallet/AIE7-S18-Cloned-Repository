# Integración con QDrant Vector Store

Este documento describe cómo usar la nueva funcionalidad de vector store con QDrant en el agente de investigación.

## 🚀 Inicio Rápido

### 1. Lanzar QDrant con Docker

```bash
# Dar permisos de ejecución al script
chmod +x launch_qdrant.sh

# Lanzar QDrant
./launch_qdrant.sh
```

QDrant estará disponible en:
- **HTTP API**: http://localhost:6333
- **gRPC API**: http://localhost:6334  
- **Web UI**: http://localhost:6333/dashboard

### 2. Instalar Dependencias

```bash
# Instalar dependencias de QDrant
pip install -r requirements_qdrant.txt

# O si usas uv
uv pip install -r requirements_qdrant.txt
```

### 3. Verificar la Integración

```bash
# Ejecutar pruebas de integración
python test_qdrant_integration.py
```

## 🔧 Configuración

### Variables de Entorno

Puedes configurar QDrant usando variables de entorno:

```bash
export ENABLE_VECTOR_STORE=true
export QDRANT_URL="127.0.0.1:6334"
export QDRANT_COLLECTION_NAME="research_documents"
export EMBEDDING_MODEL="mxbai-embed-large"
```

### Configuración en el Código

```python
from ollama_deep_researcher.configuration import Configuration

config = Configuration(
    enable_vector_store=True,
    qdrant_url="127.0.0.1:6334",
    qdrant_collection_name="research_documents",
    embedding_model="mxbai-embed-large"
)
```

## 📊 Nuevo Flujo del Grafo

El grafo ahora incluye un nuevo nodo `store_and_search_vector_store`:

```
START → generate_query → web_research → summarize_sources → 
store_and_search_vector_store → reflect_on_summary → [web_research | finalize_summary] → END
```

### Funcionalidad del Nuevo Nodo

1. **Almacenamiento**: Guarda los resultados de investigación web en QDrant
2. **Búsqueda Semántica**: Encuentra documentos relacionados usando embeddings
3. **Integración**: Los resultados se incluyen en el resumen final

## 🧠 Modelos de Embeddings

### Ollama Models Recomendados

- `mxbai-embed-large` (recomendado)
- `nomic-embed-text`
- `llama2-embedding`

### Instalar Modelo de Embeddings

```bash
# Instalar modelo de embeddings
ollama pull mxbai-embed-large
```

## 📝 Ejemplo de Uso

```python
from ollama_deep_researcher.graph import graph
from ollama_deep_researcher.configuration import Configuration

# Configurar con vector store habilitado
config = Configuration(
    enable_vector_store=True,
    qdrant_collection_name="my_research",
    embedding_model="mxbai-embed-large"
)

# Ejecutar el grafo
result = graph.invoke(
    {"research_topic": "Inteligencia Artificial"},
    config={"configurable": config}
)
```

## 🔍 Funciones de Utilidad

### Crear Vector Store

```python
from ollama_deep_researcher.utils import create_qdrant_vector_store

vector_store = create_qdrant_vector_store(
    collection_name="my_collection",
    url="127.0.0.1:6334",
    embedding_model="mxbai-embed-large"
)
```

### Almacenar Documentos

```python
from ollama_deep_researcher.utils import store_documents_in_vector_store

success = store_documents_in_vector_store(
    documents=["Documento 1", "Documento 2"],
    collection_name="my_collection",
    url="127.0.0.1:6334",
    embedding_model="mxbai-embed-large"
)
```

### Búsqueda Semántica

```python
from ollama_deep_researcher.utils import search_vector_store

results = search_vector_store(
    query="inteligencia artificial",
    collection_name="my_collection",
    url="127.0.0.1:6334",
    embedding_model="mxbai-embed-large",
    k=5
)
```

## 🐛 Solución de Problemas

### Error de Conexión

```bash
# Verificar que QDrant esté ejecutándose
curl http://localhost:6333/collections

# Verificar logs de Docker
docker logs <container_id>
```

### Error de Modelo de Embeddings

```bash
# Verificar modelos disponibles
ollama list

# Instalar modelo si no existe
ollama pull mxbai-embed-large
```

### Error de Dependencias

```bash
# Actualizar dependencias
pip install --upgrade langchain-qdrant qdrant-client langchain-ollama
```

## 📚 Recursos Adicionales

- [Documentación de QDrant](https://qdrant.tech/documentation/)
- [LangChain QDrant Integration](https://python.langchain.com/docs/integrations/vectorstores/qdrant)
- [Ollama Embeddings](https://ollama.ai/library)

## 🤝 Contribuciones

Para reportar bugs o sugerir mejoras, por favor crea un issue en el repositorio.

---

**Nota**: Asegúrate de que QDrant esté ejecutándose antes de usar la funcionalidad de vector store.


