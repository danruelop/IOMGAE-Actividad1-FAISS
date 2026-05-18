"""
Aplicación de Búsqueda Semántica con FAISS
==========================================
Actividad Individual IOMGAE - Búsqueda vectorial en entorno local

Autor: [Tu nombre]
Fecha: Mayo 2026

Descripción:
    Implementa un sistema de búsqueda semántica usando FAISS (Facebook AI 
    Similarity Search) y sentence-transformers. Convierte frases a vectores
    de embeddings y permite buscar la más similar a una consulta dada.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


def cargar_modelo_embeddings():
    """
    Carga el modelo de sentence-transformers para generar embeddings.
    
    El modelo all-MiniLM-L6-v2 genera vectores de 384 dimensiones y está
    optimizado para capturar similitud semántica entre frases.
    
    Returns:
        model: Modelo de sentence-transformers cargado
    """
    print("[INFO] Cargando modelo de embeddings...")
    print("[INFO] Modelo: all-MiniLM-L6-v2 (384 dimensiones)")
    
    # Cargar modelo pre-entrenado
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("[OK] Modelo cargado exitosamente\n")
    return model


def preparar_datos_ejemplo():
    """
    Define las frases de ejemplo proporcionadas para la actividad.
    
    Returns:
        list: Lista de frases de ejemplo
    """
    frases = [
        "El amanecer en la montaña revela colores que no existen en la ciudad.",
        "Los algoritmos cuánticos prometen cambiar la forma en que resolvemos problemas complejos.",
        "Un perro corre feliz por la playa mientras las olas rompen suavemente.",
        "La historia del arte está llena de secretos que aún no hemos descubierto.",
        "El café colombiano tiene un aroma que despierta recuerdos de infancia."
    ]
    
    print("[INFO] Frases de ejemplo cargadas:")
    for i, frase in enumerate(frases, 1):
        print(f"  {i}. {frase}")
    print()
    
    return frases


def generar_embeddings(frases, model):
    """
    Convierte las frases en vectores numéricos (embeddings) usando el modelo.
    
    Args:
        frases: Lista de frases de texto
        model: Modelo de sentence-transformers cargado
        
    Returns:
        numpy.ndarray: Matriz de embeddings (n_frases x 384) en float32
    """
    print("[INFO] Generando embeddings para las frases...")
    
    # Generar embeddings - el modelo devuelve vectores normalizados
    embeddings = model.encode(frases, convert_to_numpy=True)
    
    # Convertir a float32 (requerido por FAISS)
    embeddings = embeddings.astype('float32')
    
    print(f"[INFO] Dimensiones de embeddings: {embeddings.shape}")
    print(f"[INFO] Tipo de datos: {embeddings.dtype}")
    print("[OK] Embeddings generados\n")
    
    return embeddings


def construir_indice_faiss(embeddings):
    """
    Construye un índice FAISS para búsqueda eficiente de vectores similares.
    
    Usamos IndexFlatL2 que realiza búsqueda exacta por distancia Euclídea (L2).
    Es el índice más simple pero garantiza resultados precisos.
    
    Args:
        embeddings: Matriz de embeddings (n x 384)
        
    Returns:
        index: Índice FAISS construido y entrenado
    """
    print("[INFO] Construyendo índice FAISS...")
    print("[INFO] Tipo de índice: IndexFlatL2 (búsqueda exacta L2)")
    
    # Obtener dimensión de los vectores
    dimension = embeddings.shape[1]  # 384 dimensiones
    
    # Crear índice plano con distancia L2 (Euclídea)
    index = faiss.IndexFlatL2(dimension)
    
    # Añadir los vectores al índice
    index.add(embeddings)
    
    print(f"[INFO] Vectores añadidos al índice: {index.ntotal}")
    print("[OK] Índice FAISS construido exitosamente\n")
    
    return index


def buscar_similar(consulta, model, index, frases, k=1):
    """
    Realiza una búsqueda semántica para encontrar la frase más similar.
    
    Args:
        consulta: Texto de búsqueda en lenguaje natural
        model: Modelo de embeddings cargado
        index: Índice FAISS construido
        frases: Lista original de frases
        k: Número de resultados a retornar (por defecto 1)
        
    Returns:
        tuple: (frase_mas_similar, distancia, indice)
    """
    print(f"[INFO] Realizando búsqueda semántica...")
    print(f"[INFO] Consulta: '{consulta}'")
    
    # Convertir consulta a embedding
    embedding_consulta = model.encode([consulta], convert_to_numpy=True)
    embedding_consulta = embedding_consulta.astype('float32')
    
    # Buscar los k vectores más cercanos
    distancias, indices = index.search(embedding_consulta, k)
    
    # Extraer resultado
    indice_resultado = indices[0][0]
    distancia = distancias[0][0]
    frase_resultado = frases[indice_resultado]
    
    print(f"[INFO] Resultado encontrado (índice {indice_resultado}):")
    print(f"  -> '{frase_resultado}'")
    print(f"  -> Distancia L2: {distancia:.4f}\n")
    
    return frase_resultado, distancia, indice_resultado


def demostracion_completa():
    """
    Ejecuta una demostración completa del sistema de búsqueda semántica.
    """
    print("=" * 70)
    print("SISTEMA DE BÚSQUEDA SEMÁNTICA CON FAISS")
    print("Actividad IOMGAE - Modelos Generativos y Agentes Inteligentes")
    print("=" * 70)
    print()
    
    # 1. Cargar modelo
    modelo = cargar_modelo_embeddings()
    
    # 2. Preparar datos
    frases = preparar_datos_ejemplo()
    
    # 3. Generar embeddings
    embeddings = generar_embeddings(frases, modelo)
    
    # 4. Construir índice FAISS
    index = construir_indice_faiss(embeddings)
    
    # 5. Realizar consultas de ejemplo
    print("=" * 70)
    print("CONSULTAS DE DEMOSTRACIÓN")
    print("=" * 70)
    print()
    
    # Consulta 1: Relacionada con naturaleza/montaña
    consulta1 = "imágenes de naturaleza silvestre"
    print(f"\n--- Consulta 1 ---")
    resultado1, dist1, idx1 = buscar_similar(consulta1, modelo, index, frases)
    
    # Consulta 2: Relacionada con tecnología
    consulta2 = "computación avanzada y nuevos paradigmas"
    print(f"\n--- Consulta 2 ---")
    resultado2, dist2, idx2 = buscar_similar(consulta2, modelo, index, frases)
    
    # Consulta 3: Relacionada con playa/vacaciones
    consulta3 = "diversión en la costa con mascotas"
    print(f"\n--- Consulta 3 ---")
    resultado3, dist3, idx3 = buscar_similar(consulta3, modelo, index, frases)
    
    # Resumen final
    print("=" * 70)
    print("RESUMEN DE RESULTADOS")
    print("=" * 70)
    print()
    print("Consulta 1: 'imágenes de naturaleza silvestre'")
    print(f"  -> Resultado: '{resultado1}'")
    print(f"  -> Similitud: {dist1:.4f}")
    print()
    print("Consulta 2: 'computación avanzada y nuevos paradigmas'")
    print(f"  -> Resultado: '{resultado2}'")
    print(f"  -> Similitud: {dist2:.4f}")
    print()
    print("Consulta 3: 'diversión en la costa con mascotas'")
    print(f"  -> Resultado: '{resultado3}'")
    print(f"  -> Similitud: {dist3:.4f}")
    print()
    print("=" * 70)


def busqueda_interactiva():
    """
    Permite al usuario realizar búsquedas interactivas.
    """
    print("\n" + "=" * 70)
    print("MODO INTERACTIVO")
    print("=" * 70)
    print("Escribe tu consulta (o 'salir' para terminar):")
    print()
    
    # Cargar componentes
    modelo = cargar_modelo_embeddings()
    frases = preparar_datos_ejemplo()
    embeddings = generar_embeddings(frases, modelo)
    index = construir_indice_faiss(embeddings)
    
    while True:
        consulta = input("\nTu consulta: ").strip()
        
        if consulta.lower() in ['salir', 'exit', 'quit']:
            print("\n[OK] Saliendo del programa. ¡Hasta luego!")
            break
        
        if not consulta:
            print("[WARNING] Por favor escribe una consulta válida")
            continue
        
        try:
            resultado, distancia, indice = buscar_similar(
                consulta, modelo, index, frases
            )
            print(f"\n{'='*70}")
            print(f"RESULTADO:")
            print(f"{'='*70}")
            print(f"Consulta: '{consulta}'")
            print(f"Frase más similar: '{resultado}'")
            print(f"Distancia L2: {distancia:.4f}")
            print(f"Índice en base: {indice}")
            print(f"{'='*70}")
        except Exception as e:
            print(f"[ERROR] Ha ocurrido un error: {e}")


if __name__ == "__main__":
    # Ejecutar demostración automática
    demostracion_completa()
    
    # Preguntar si quiere modo interactivo
    print("\n")
    respuesta = input("¿Deseas probar el modo interactivo? (s/n): ").strip().lower()
    
    if respuesta in ['s', 'si', 'yes', 'y']:
        busqueda_interactiva()
    else:
        print("\n[OK] Programa finalizado.")
