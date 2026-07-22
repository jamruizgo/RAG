# LangGraph + PGVector RAG System (Open Source Version)

Este repositorio contiene un sistema modular de Retrieval-Augmented Generation (RAG) construido con LangChain, LangGraph y PGVector ejecutándose en Docker. 

Para esta versión se utilizaron alternativas 100% gratuitas y de código abierto: **Hugging Face** para los embeddings locales (modelo `all-MiniLM-L6-v2`) y **Groq** para la generación de respuestas mediante el LLM (modelo `Llama-3.1-8b-instant`).

## Instrucciones de Configuración

1. **Levantar la base de datos PGVector**:
   El archivo `docker-compose.yml` está configurado para mapear el puerto 5433 y evitar conflictos con instalaciones locales. Ejecuta:
   docker-compose up -d

2. **Instalar Dependencias**:
pip install -r requirements.txt

3. **Configurar Variables de Entorno**:
Crea un archivo .env en la raíz del proyecto y agrega tu clave de API de Groq:
GROQ_API_KEY=tu_clave_de_groq_aqui

# Flujo de Ejecución y Resultados de Ejemplo
**Fase 1: Ingesta de Documentos (ingest.py)** 

Este script carga el archivo sample.txt, lo divide en fragmentos (chunks), genera los embeddings usando Hugging Face de forma local, y los almacena en la tabla de PGVector.

Ejecutar desde Visual Studio code o la ventana de comandos: python ingest.py

Salida Esperada:
1. Cargando el documento...
2. Dividiendo el texto en fragmentos...
3. Creando embeddings (Hugging Face) y almacenando en PGVector...
Loading weights: 100%|█████████████████████████| 103/103 [00:00<00:00, 3077.70it/s]
¡Éxito! Se han ingerido 1 fragmentos en PGVector.

**Fase 2: Ejecución de la Consulta (query.py)**

Este script orquesta el flujo con LangGraph. El estado pasa por un nodo de recuperación (retrieve) que busca similitud vectorial en PGVector, y luego pasa a un nodo de generación (generate) donde Llama 3.1 procesa la respuesta.

Ejecutar desde Visual Studio code o la ventana de comandos: python query.py

Loading weights: 100%|█████████████████████████| 103/103 [00:00<00:00, 2449.25it/s]
Pregunta del usuario: ¿[Insertar su pregunta]?

--- NODO: RECUPERANDO CONTEXTO ---
--- NODO: GENERANDO RESPUESTA ---

Respuesta Final:
Respuesta basada en el contexto recuperado y generada por Llama 3.1.

La respuesta final se muestra en la consola, y también se puede personalizar el flujo de trabajo modificando los nodos en `query.py` según las necesidades del usuario.

El contexto se puede modificar desde el archivo `sample.txt`.

# Ejemplo de Pregunta y Respuesta
Como ejemplo se uso el texto plano extraido de Wikipedia sobre Colombia, y se realizaron consultas como:
Query: ¿Cuál es la capital de Colombia?

Output: 
Pregunta del usuario: ¿Cuál es la capital de Colombia?

--- NODO: RECUPERANDO CONTEXTO ---
--- NODO: GENERANDO RESPUESTA ---

Respuesta Final:
La capital de Colombia es Bogotá.

________________________

Si preguntamos algo más complejo obtenemos resultados como:

Output: Pregunta del usuario: ¿Cuál es la moneda de Colombia y cuál es su población aproximada?

--- NODO: RECUPERANDO CONTEXTO ---
--- NODO: GENERANDO RESPUESTA ---

Respuesta Final:
No hay información específica sobre la población de Colombia en el texto proporcionado. Sin embargo, puedo proporcionarte la información sobre la moneda de Colombia.

La moneda oficial de Colombia es el peso colombiano (COP).