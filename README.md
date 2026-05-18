# Búsqueda Semántica con FAISS

**Actividad Individual IOMGAE**  
*Modelos Generativos y Agentes Inteligentes*  
Máster Universitario en Inteligencia Artificial - UNIR

---

## Descripción

Esta aplicación implementa un sistema de búsqueda semántica utilizando **FAISS** (Facebook AI Similarity Search) y **Sentence Transformers**. Permite buscar frases similares semánticamente a partir de una consulta en lenguaje natural.

## Arquitectura de la Solución

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Frases de     │────▶│  Generación de   │────▶│  Índice FAISS   │
│   ejemplo       │     │   Embeddings     │     │  (vectores 384d)│
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                                          │
                           ┌──────────────────┐          │
                           │  Modelo          │          ▼
                           │  all-MiniLM-L6-v2│    ┌─────────────────┐
                           │  (384 dims)      │    │  Búsqueda por   │
                           └──────────────────┘    │  similitud L2   │
                                    │              └─────────────────┘
                                    ▼                       │
                           ┌──────────────────┐            ▼
                           │  Consulta usuario │    ┌─────────────────┐
                           │  (texto plano)    │    │  Frase más      │
                           └──────────────────┘    │  similar        │
                                                  └─────────────────┘
```

## Características

- ✅ **Búsqueda semántica** basada en embeddings neuronales
- ✅ **Modelo optimizado**: all-MiniLM-L6-v2 (vectores de 384 dimensiones)
- ✅ **Índice FAISS** eficiente con búsqueda exacta L2
- ✅ **Modo demostración** automática con ejemplos predefinidos
- ✅ **Modo interactivo** para consultas del usuario
- ✅ Procesamiento completamente **local** (sin llamadas a APIs externas)

## Requisitos

- Python 3.8 o superior
- 2GB de RAM mínimo (para cargar el modelo)
- Espacio en disco: ~500MB (para el modelo y dependencias)

## Instalación

### 1. Clonar o descargar el proyecto

```bash
cd iomgae/
```

### 2. Crear entorno virtual (recomendado)

```bash
# Crear entorno
python -m venv venv

# Activar entorno
# En Windows:
venv\Scripts\activate
# En macOS/Linux:
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

**Nota**: La primera vez descargará el modelo all-MiniLM-L6-v2 (~80MB) automáticamente.

## Uso

### Ejecución básica

```bash
python busqueda_semantica_faiss.py
```

Esto ejecutará:
1. Carga del modelo de embeddings
2. Generación de embeddings para las 5 frases de ejemplo
3. Construcción del índice FAISS
4. **3 consultas de demostración** automáticas
5. Opción de entrar en **modo interactivo**

### Modo interactivo

Después de la demostración automática, puedes probar tus propias consultas:

```
Tu consulta: fotografía de naturaleza
...
Resultado: 'El amanecer en la montaña revela colores que no existen en la ciudad.'
```

## Explicación Técnica

### 1. Embeddings (Vectorización)

El modelo `all-MiniLM-L6-v2` convierte texto en vectores de 384 dimensiones que capturan el **significado semántico**:

- Frases similares en significado → vectores cercanos en el espacio 384D
- La cercanía se mide con distancia Euclídea (L2) o similitud coseno

### 2. Índice FAISS

**IndexFlatL2**: Búsqueda exhaustiva exacta usando distancia Euclídea.

Ventajas:
- Resultados 100% precisos (sin aproximación)
- Implementación optimizada en C++
- Búsqueda rápida en conjuntos pequeños (<10K vectores)

### 3. Proceso de Búsqueda

1. **Query** → Modelo → Vector 384D
2. Índice FAISS compara con todos los vectores almacenados
3. Retorna el índice del vector con menor distancia L2
4. Mapeamos el índice a la frase original

## Estructura del Código

```
busqueda_semantica_faiss.py
├── cargar_modelo_embeddings()    # Carga all-MiniLM-L6-v2
├── preparar_datos_ejemplo()      # Define las 5 frases
├── generar_embeddings()          # Vectorización
├── construir_indice_faiss()      # Crea IndexFlatL2
├── buscar_similar()              # Búsqueda semántica
├── demostracion_completa()       # Ejecución automática
└── busqueda_interactiva()        # Modo interactivo
```

## Frases de Ejemplo (Dataset)

| # | Frase | Tema |
|---|-------|------|
| 1 | El amanecer en la montaña... | Naturaleza |
| 2 | Los algoritmos cuánticos... | Tecnología |
| 3 | Un perro corre feliz... | Ocio/Playa |
| 4 | La historia del arte... | Arte/Cultura |
| 5 | El café colombiano... | Sensorial/Gusto |

## Ejemplos de Consultas y Resultados

| Consulta | Resultado Esperado | ¿Por qué? |
|----------|-------------------|-----------|
| "imágenes de naturaleza" | Frase 1 (amanecer) | Similitud semántica con naturaleza |
| "innovación tecnológica" | Frase 2 (algoritmos) | Contexto tecnológico/computación |
| "vacaciones en la playa" | Frase 3 (perro/olas) | Contexto de playa/ocio |

## Solución de Problemas

### Error: "No module named 'faiss'"
```bash
pip install faiss-cpu
```

### Error: "No module named 'sentence_transformers'"
```bash
pip install sentence-transformers
```

### Primera ejecución lenta
Es normal. La primera vez descarga el modelo (~80MB). Las siguientes usan caché local.

### Out of Memory
El modelo requiere ~500MB de RAM. Cierra otras aplicaciones si hay problemas.

## Referencias

- [FAISS Documentation](https://faiss.ai/)
- [Sentence Transformers](https://www.sbert.net/)
- [Modelo all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Autor

[Nombre del estudiante]  
Máster Universitario en Inteligencia Artificial  
Universidad Internacional de La Rioja (UNIR)  
Mayo 2026
