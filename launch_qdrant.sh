#!/bin/bash

# Script para lanzar QDrant con Docker
# Basado en: https://qdrant.tech/documentation/quickstart/

echo "🚀 Lanzando QDrant con Docker..."

# Crear directorio para persistir datos de QDrant
mkdir -p ./qdrant_storage

# Lanzar QDrant container
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant

echo "✅ QDrant está ejecutándose en:"
echo "   - HTTP API: http://localhost:6333"
echo "   - gRPC API: http://localhost:6334"
echo "   - Web UI: http://localhost:6333/dashboard"
echo ""
echo "Para detener: Ctrl+C"
echo "Para ejecutar en background: docker run -d ..."

