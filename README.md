# Realtime Translate Bridge

Aplicacion local para traducir voz en tiempo real y reenviarla como audio sintetizado hacia un dispositivo virtual de salida. Esta pensada para reuniones, demos o llamadas donde una persona habla por su microfono fisico y otra aplicacion recibe la traduccion como si fuera un microfono nuevo.

## Descripcion corta

Realtime Translate Bridge captura voz desde un microfono, la traduce en vivo, genera una nueva voz sintetizada con TTS configurable y la redirige hacia un dispositivo virtual para usarla como entrada en videollamadas u otras aplicaciones.

## Que hace

- Captura audio desde un microfono local.
- Lo envia al endpoint de traduccion realtime de OpenAI.
- Muestra en pantalla la transcripcion traducida.
- Toma esa transcripcion traducida y genera audio nuevo con TTS de OpenAI.
- Permite elegir la voz del TTS desde la interfaz.
- Permite elegir entre TTS remoto de OpenAI y XTTS local.
- Reproduce el audio sintetizado hacia un dispositivo de salida, por ejemplo un cable virtual.
- Guarda un WAV opcional con el audio final despues del buffer de reproduccion, es decir, una referencia muy cercana a lo que sale al dispositivo virtual.

## Flujo interno

```text
Microfono fisico
  -> captura PCM 24 kHz
  -> Realtime Translation
  -> transcript traducido
  -> segmentacion hibrida por puntuacion, pausa, tiempo y longitud
  -> cola TTS
  -> generacion de audio sintetizado
  -> remuestreo al sample rate de salida
  -> jitter buffer de reproduccion
  -> dispositivo de salida virtual
  -> WAV final post-buffer
```

## Arquitectura

### Backend

- `server.py`
  - Expone la API HTTP y WebSocket.
  - Sirve la interfaz web.
  - Publica dispositivos de entrada/salida y lenguajes.
  - Arranca y detiene sesiones de traduccion.
  - Emite metricas de la sesion al navegador.

- `translator.py`
  - Captura audio del microfono con `sounddevice`.
  - Mantiene la conexion WebSocket con Realtime Translation.
  - Recibe transcript traducido.
  - Segmenta el texto y lo manda al backend TTS seleccionado.
  - Convierte PCM, remuestrea con `scipy`, administra el buffer de playback y guarda el WAV final.
  - Hace cierre graceful para no cortar la ultima frase al presionar `Stop`.

- `tts_backends/`
  - `openai_speech.py`: backend para `https://api.openai.com/v1/audio/speech`.
  - `local_xtts.py`: backend local XTTS con worker persistente en `env-xtts`.
  - `__init__.py`: tipos compartidos para chunks PCM.

- `voices/`
  - Carpeta de voces locales. Cada `.wav` aparece como opcion seleccionable cuando se usa `Local XTTS`.

### Frontend

- `static/index.html`
  - Dashboard en una sola pagina.
  - Selector de dispositivos, idioma, proveedor/modelo/voz TTS y sample rate.
  - Transcript visible en vivo.
  - Panel de metricas del pipeline.
  - Estado del worker local XTTS.

## Herramientas usadas

- Python 3
- FastAPI
- Uvicorn
- WebSockets
- `sounddevice`
- `numpy`
- `scipy`
- `python-dotenv`
- OpenAI Realtime Translation
- OpenAI Text-to-Speech
- HTML/CSS/JavaScript sin framework

## Requisitos

1. Python instalado.
2. Un dispositivo de entrada de audio funcional.
3. Una clave de API de OpenAI.
4. Opcional, pero recomendado para llamadas: un cable virtual de audio.

## Configuracion del entorno

1. Crear un archivo `.env` a partir de `.env.example`.
2. Completar la clave:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

## Dependencias

Instalar las librerias necesarias:

```powershell
pip install fastapi uvicorn sounddevice websocket-client scipy numpy python-dotenv
```

## Ejecutar la app

Desde la carpeta del proyecto:

```powershell
python server.py
```

Luego abrir:

```text
http://127.0.0.1:7860
```

## Uso basico

1. Elegir el microfono fisico en `Input`.
2. Elegir el dispositivo de salida.
3. Elegir el idioma destino.
4. Elegir el proveedor TTS.
5. Si se usa OpenAI, elegir el modelo TTS.
6. Elegir la voz TTS.
7. Seleccionar el sample rate de salida.
8. Marcar o desmarcar `Save WAV recording`.
9. Presionar `Start Translation`.
10. Hablar normalmente.
11. Presionar `Stop` al terminar.

La app espera a drenar texto pendiente, cola TTS y buffer de audio antes de cerrar, para reducir el riesgo de cortar la ultima frase.

Para comparar latencia de TTS, probar primero `tts-1`, que prioriza menor latencia con menor calidad. `gpt-4o-mini-tts` suele dar mejor control/calidad, y `tts-1-hd` prioriza calidad sobre latencia. Los modelos `gpt-realtime` pertenecen al flujo Realtime y no son un reemplazo directo para el endpoint `audio/speech` que usa esta app.

Para usar XTTS local, la app busca Python en:

```text
C:\Users\<usuario>\.conda\envs\env-xtts\python.exe
```

Tambien se puede definir `XTTS_PYTHON` con la ruta del Python a usar. El worker local se inicia con la app, carga XTTS una sola vez y precalcula las voces de `voices/` para que durante la sesion solo tenga que sintetizar texto.

## Como redireccionar el audio a un microfono virtual

En Windows, una forma comun es usar un cable virtual de audio como VB-CABLE.

### Configuracion esperada

- En esta app:
  - `Output`: `CABLE Input (VB-Audio Virtual Cable)`

- En la aplicacion destino:
  - Zoom, Teams, Meet, Discord u otra app
  - `Microphone`: `CABLE Output (VB-Audio Virtual Cable)`

### Que significa eso

El audio traducido sale de esta aplicacion hacia `CABLE Input`.
El cable virtual lo expone del otro lado como `CABLE Output`.
La aplicacion de videollamada toma `CABLE Output` como si fuera un microfono real.

```text
App de traduccion
  -> CABLE Input
  -> cable virtual
  -> CABLE Output
  -> Zoom / Teams / Meet como microfono
```

## Archivo WAV

Si `Save WAV recording` esta activado, se genera:

```text
translated_output.wav
```

Ese archivo se guarda despues del buffer de reproduccion, con el sample rate de salida configurado. Sirve para comparar lo escuchado por la otra persona contra el audio final producido por la app.

## Metricas visibles

Las metricas actuales reflejan el pipeline nuevo basado en transcript traducido y TTS:

- `Runtime`
- `Connect Time`
- `TTS Provider`
- `First Transcript`
- `First TTS Audio`
- `First Playback`
- `Latest Segment E2E`
- `Text Wait`
- `Flush Reason`
- `Flush To Queue`
- `TTS First Byte`
- `Flush To Audio`
- `Flush To Playback`
- `Average Segment E2E`
- `Average TTS Request`
- `TTS Audio Len`
- `TTS RTF`
- `Average Queue Wait`
- `Last Queue Wait`
- `Last TTS Request`
- `Playback Writes`
- `Playback Buffer`
- `Start Delay`
- `Underruns`
- `Last Starve`
- `TTS Pending`
- `TTS Done`
- `Audio Chunks`
- `Audio Output`

Estas metricas ayudan a distinguir:

- demora de conexion inicial,
- demora inicial de traduccion,
- espera de segmentacion,
- si el signo `.`, `!` o `?` se detecta rapido,
- si el audio sale por puntuacion, pausa, frase parcial, tiempo maximo o longitud maxima,
- cola TTS,
- tiempo de generacion de voz,
- comportamiento del buffer de salida,
- y posibles vacios de reproduccion.

Para diagnosticar latencia entre texto visible y audio:

- `Runtime`, `First Transcript`, `First TTS Audio` y `First Playback` se miden desde que la sesion Realtime queda conectada. La demora previa queda separada en `Connect Time`.
- `Connect Time` mide desde que se inicia la sesion local hasta que se establece la conexion Realtime y se envia la configuracion inicial.
- `TTS Provider` deja claro si la sesion uso OpenAI o XTTS local, junto con modelo y voz.
- `Text Wait` mide cuanto tiempo estuvo el texto visible acumulandose hasta que se disparo un flush.
- `Flush Reason` muestra que regla disparo el ultimo segmento: `Punctuation`, `Phrase`, `Idle`, `Max Wait`, `Max Chars` o `Final`.
- `Flush To Queue` deberia estar cerca de 0 ms. Si sube, el problema esta en la deteccion/encolado local.
- `TTS First Byte` mide el tiempo del request de speech hasta recibir los primeros bytes de audio.
- `Flush To Audio` mide desde que se disparo el flush hasta que llego el primer audio del TTS.
- `Flush To Playback` mide desde que se disparo el flush hasta el primer `write` al dispositivo de salida. Este es el numero mas cercano a "ya deberia escucharse", aunque el driver o cable virtual todavia puede agregar algo de buffer propio.
- `TTS Audio Len` mide cuantos ms de audio genero el ultimo segmento.
- `TTS RTF` mide tiempo de generacion dividido por duracion del audio. Menor que `1.0` significa mas rapido que tiempo real; mayor que `1.0` indica que el backend no alcanza el ritmo del habla/audio.

La segmentacion no espera siempre un punto final. La puntuacion `.`, `!` y `?` sigue siendo el flush mas fuerte, pero tambien puede cortar por:

- pausa sin nuevos deltas de transcript,
- limite maximo de tiempo del segmento,
- limite maximo de caracteres,
- marcas de frase como `,`, `;` o `:` cuando el fragmento ya parece pronunciable.

Las reglas son adaptativas: si hay cola TTS o mucho audio pendiente de playback, la app agrupa mas texto; si el sistema esta libre, corta antes para bajar latencia.

## Notas operativas

- Si el audio final suena natural pero con mas latencia, suele deberse al tiempo necesario para traducir, segmentar y sintetizar por TTS.
- Si `Underruns` crece mucho y el audio se corta, el buffer o el ritmo de generacion TTS pueden necesitar ajuste.
- Si la voz elegida no convence, se puede cambiar desde el selector `TTS voice`.
- Al detener una sesion, el cierre es graceful y puede tardar unos segundos si aun queda audio por emitir.
- The synthesized voice is AI-generated.

## Estructura del proyecto

```text
.
|-- server.py
|-- translator.py
|-- static/
|   `-- index.html
|-- .env.example
`-- README.md
```
