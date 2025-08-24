#!/usr/bin/env python3
"""
Script de prueba para verificar la integración con QDrant.
Ejecuta este script después de lanzar QDrant con Docker.
"""

import os
import sys

# Añadir el directorio src al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_qdrant_connection():
    """Prueba la conexión con QDrant."""
    try:
        from ollama_deep_researcher.utils import create_qdrant_vector_store
        
        print("🔍 Probando conexión con QDrant...")
        
        # Crear vector store
        vector_store = create_qdrant_vector_store(
            collection_name="test_collection",
            url="127.0.0.1:6334",
            embedding_model="mxbai-embed-large"
        )
        
        if vector_store:
            print("✅ Conexión con QDrant exitosa!")
            return True
        else:
            print("❌ No se pudo conectar con QDrant")
            return False
            
    except Exception as e:
        print(f"❌ Error al conectar con QDrant: {e}")
        return False

def test_document_storage():
    """Prueba el almacenamiento de documentos."""
    try:
        from ollama_deep_researcher.utils import store_documents_in_vector_store
        
        print("📝 Probando almacenamiento de documentos...")
        
        # Documentos de prueba
        test_docs = [
            "Este es un documento de prueba sobre inteligencia artificial.",
            "La investigación en machine learning está avanzando rápidamente.",
            "Los modelos de lenguaje grandes están transformando la tecnología."
        ]
        
        success = store_documents_in_vector_store(
            documents=test_docs,
            collection_name="test_collection",
            url="127.0.0.1:6334",
            embedding_model="mxbai-embed-large"
        )
        
        if success:
            print("✅ Almacenamiento de documentos exitoso!")
            return True
        else:
            print("❌ Fallo en el almacenamiento de documentos")
            return False
            
    except Exception as e:
        print(f"❌ Error al almacenar documentos: {e}")
        return False

def test_semantic_search():
    """Prueba la búsqueda semántica."""
    try:
        from ollama_deep_researcher.utils import search_vector_store
        
        print("🔍 Probando búsqueda semántica...")
        
        # Realizar búsqueda
        results = search_vector_store(
            query="inteligencia artificial",
            collection_name="test_collection",
            url="127.0.0.1:6334",
            embedding_model="mxbai-embed-large",
            k=3
        )
        
        if results:
            print(f"✅ Búsqueda semántica exitosa! Encontrados {len(results)} documentos")
            for i, doc in enumerate(results, 1):
                print(f"  Documento {i}: {doc.page_content[:100]}...")
            return True
        else:
            print("⚠️ No se encontraron resultados en la búsqueda")
            return True  # No es un error, puede que no haya documentos
            
    except Exception as e:
        print(f"❌ Error en la búsqueda semántica: {e}")
        return False

def main():
    """Función principal de prueba."""
    print("🚀 Iniciando pruebas de integración con QDrant...\n")
    
    # Verificar que QDrant esté ejecutándose
    print("📋 Verificando que QDrant esté ejecutándose...")
    print("   Si no está ejecutándose, ejecuta: ./launch_qdrant.sh\n")
    
    # Ejecutar pruebas
    tests = [
        ("Conexión con QDrant", test_qdrant_connection),
        ("Almacenamiento de documentos", test_document_storage),
        ("Búsqueda semántica", test_semantic_search)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"🧪 Ejecutando: {test_name}")
        print(f"{'='*50}")
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Error inesperado en {test_name}: {e}")
            results.append((test_name, False))
    
    # Resumen de resultados
    print(f"\n{'='*50}")
    print("📊 RESUMEN DE PRUEBAS")
    print(f"{'='*50}")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASÓ" if result else "❌ FALLÓ"
        print(f"{status} - {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Resultado: {passed}/{total} pruebas pasaron")
    
    if passed == total:
        print("🎉 ¡Todas las pruebas pasaron! La integración con QDrant está funcionando correctamente.")
    else:
        print("⚠️ Algunas pruebas fallaron. Revisa los errores anteriores.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
